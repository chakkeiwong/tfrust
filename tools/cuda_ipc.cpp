// Standalone Linux CUDA driver probe. Only a handle and a one-byte release cross the socket.
#include <cuda.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

static void check(CUresult status, const char* call) {
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(status, &name);
        throw std::runtime_error(std::string(call) + " returned " + (name ? name : "unknown CUDA error"));
    }
}
#define CUDA(call) check((call), #call)

struct Packet {
    size_t bytes{};
    CUipcMemHandle legacy{};
};

// Both ends run this executable on the same host and have the same ABI.
static void exchange(int socket, Packet& packet, int& fd, bool sending) {
    iovec data{&packet, sizeof(packet)};
    msghdr msg{};
    msg.msg_iov = &data;
    msg.msg_iovlen = 1;
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    if (!sending || fd >= 0) {
        msg.msg_control = control;
        msg.msg_controllen = sizeof(control);
    }
    if (sending && fd >= 0) {
        auto* header = CMSG_FIRSTHDR(&msg);
        header->cmsg_level = SOL_SOCKET;
        header->cmsg_type = SCM_RIGHTS;
        header->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(header), &fd, sizeof(fd));
    }
    auto count = sending ? sendmsg(socket, &msg, MSG_NOSIGNAL) : recvmsg(socket, &msg, MSG_CMSG_CLOEXEC);
    if (count != sizeof(packet) || (msg.msg_flags & (MSG_CTRUNC | MSG_TRUNC))) {
        throw std::runtime_error("incomplete socket message");
    }
    if (!sending) {
        auto* header = CMSG_FIRSTHDR(&msg);
        if (header && header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_RIGHTS &&
            header->cmsg_len == CMSG_LEN(sizeof(int))) {
            std::memcpy(&fd, CMSG_DATA(header), sizeof(fd));
        }
    }
}

static CUdeviceptr map_local(CUmemGenericAllocationHandle handle, size_t bytes, CUmemLocation location) {
    CUdeviceptr ptr;
    CUDA(cuMemAddressReserve(&ptr, bytes, 0, 0, 0));
    CUDA(cuMemMap(ptr, bytes, 0, handle, 0));
    CUmemAccessDesc access{};
    access.location = location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUDA(cuMemSetAccess(ptr, bytes, &access, 1));
    CUDA(cuMemRelease(handle));  // The local mapping retains a reference.
    return ptr;
}

static void run(int socket, bool producer, bool vmm) {
    Packet packet{};
    int fd = -1;
    if (!producer) exchange(socket, packet, fd, false);
    CUDA(cuInit(0));
    CUdevice device;
    CUDA(cuDeviceGet(&device, 0));
    CUcontext context;
    CUDA(cuDevicePrimaryCtxRetain(&context, device));
    CUDA(cuCtxSetCurrent(context));
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

    CUdeviceptr ptr;
    CUmemGenericAllocationHandle handle;
    const std::array<unsigned, 2> original{17, 23}, modified{43, 43};
    std::array<unsigned, 2> observed{};
    char release = 'R';
    if (producer) {
        if (vmm) {
            CUDA(cuMemGetAllocationGranularity(&packet.bytes, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
            CUDA(cuMemCreate(&handle, packet.bytes, &prop, 0));
            CUDA(cuMemExportToShareableHandle(&fd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
            ptr = map_local(handle, packet.bytes, prop.location);
        } else {
            packet.bytes = 2 * 1024 * 1024;
            CUDA(cuMemAlloc(&ptr, packet.bytes));
            int capable = 0;
            CUDA(cuPointerGetAttribute(&capable, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE, ptr));
            std::cerr << "producer allocation reports legacy IPC capability " << capable << '\n';
            CUDA(cuIpcGetMemHandle(&packet.legacy, ptr));
        }
        CUDA(cuMemcpyHtoD(ptr, original.data(), sizeof(original)));
        CUDA(cuCtxSynchronize());
        exchange(socket, packet, fd, true);
        if (fd >= 0) close(fd);
        if (recv(socket, &release, 1, 0) != 1 || release != 'R')
            throw std::runtime_error("consumer did not release the mapping");
        CUDA(cuMemcpyDtoH(observed.data(), ptr, sizeof(observed)));
        if (observed != modified) throw std::runtime_error("producer read incorrect return values");
    } else {
        if (vmm) {
            if (fd < 0) throw std::runtime_error("missing SCM_RIGHTS descriptor");
            CUDA(cuMemImportFromShareableHandle(&handle, reinterpret_cast<void*>(static_cast<intptr_t>(fd)),
                                                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
            close(fd);
            ptr = map_local(handle, packet.bytes, prop.location);
        } else {
            CUDA(cuIpcOpenMemHandle(&ptr, packet.legacy, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS));
        }
        CUDA(cuMemcpyDtoH(observed.data(), ptr, sizeof(observed)));
        if (observed != original) throw std::runtime_error("consumer read incorrect initial values");
        CUDA(cuMemsetD32(ptr, modified[0], modified.size()));
        CUDA(cuCtxSynchronize());
    }
    if (vmm) {
        CUDA(cuMemUnmap(ptr, packet.bytes));
        CUDA(cuMemAddressFree(ptr, packet.bytes));
    } else if (producer) {
        CUDA(cuMemFree(ptr));
    } else {
        CUDA(cuIpcCloseMemHandle(ptr));
    }
    if (!producer && send(socket, &release, 1, MSG_NOSIGNAL) != 1)
        throw std::runtime_error("could not acknowledge release");
    CUDA(cuDevicePrimaryCtxRelease(device));
}

int main(int argc, char** argv) {
    try {
        if ((argc != 2 && argc != 3) || (std::string(argv[1]) != "vmm" && std::string(argv[1]) != "legacy"))
            throw std::runtime_error("usage: cuda_ipc vmm|legacy");
        bool vmm = std::string(argv[1]) == "vmm";
        if (argc == 3) {
            run(std::stoi(argv[2]), false, vmm);
            return 0;
        }
        int sockets[2];
        if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets) < 0) throw std::runtime_error(std::strerror(errno));
        std::string child_fd = std::to_string(sockets[1]);
        pid_t pid = fork();
        if (pid < 0) throw std::runtime_error(std::strerror(errno));
        if (pid == 0) {
            close(sockets[0]);
            execl("/proc/self/exe", argv[0], argv[1], child_fd.c_str(), static_cast<char*>(nullptr));
            _exit(127);
        }
        close(sockets[1]);
        std::exception_ptr error;
        try { run(sockets[0], true, vmm); } catch (...) { error = std::current_exception(); }
        close(sockets[0]);
        int status;
        while (waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) throw std::runtime_error(std::strerror(errno));
        }
        if (error) std::rethrow_exception(error);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) throw std::runtime_error("consumer failed");
        std::cout << argv[1] << " GPU IPC passed: producer [17, 23], consumer wrote [43, 43], producer verified\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
