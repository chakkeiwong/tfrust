/* One-shot native C API runner for a GraphDef with one float64 [T,1] feed and a scalar fetch. */
#include <tensorflow/c/c_api.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(TF_Status *status) {
    if (TF_GetCode(status) != TF_OK) {
        fprintf(stderr, "%s\n", TF_Message(status));
        exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: tf_graph_runner graph.pb feed fetch y1 [y2 ...]\n");
        return 1;
    }
    FILE *file = fopen(argv[1], "rb");
    if (!file || fseek(file, 0, SEEK_END) != 0) return 1;
    long length = ftell(file);
    if (length <= 0 || fseek(file, 0, SEEK_SET) != 0) return 1;
    char *content = malloc((size_t)length);
    if (!content || fread(content, 1, (size_t)length, file) != (size_t)length) return 1;
    fclose(file);
    TF_Buffer *buffer = TF_NewBufferFromString(content, (size_t)length);
    free(content);
    TF_Graph *graph = TF_NewGraph();
    TF_Status *status = TF_NewStatus();
    TF_ImportGraphDefOptions *import = TF_NewImportGraphDefOptions();
    TF_GraphImportGraphDef(graph, buffer, import, status);
    check(status);
    TF_DeleteBuffer(buffer);
    TF_DeleteImportGraphDefOptions(import);
    TF_Output feed = {TF_GraphOperationByName(graph, argv[2]), 0};
    TF_Output fetch = {TF_GraphOperationByName(graph, argv[3]), 0};
    if (!feed.oper || !fetch.oper) {
        fprintf(stderr, "feed or fetch operation missing\n");
        return 1;
    }
    int64_t dims[2] = {argc - 4, 1};
    TF_Tensor *input = TF_AllocateTensor(TF_DOUBLE, dims, 2, (size_t)dims[0] * sizeof(double));
    if (!input) return 1;
    double *values = TF_TensorData(input);
    for (int i = 4; i < argc; ++i) {
        char *end;
        errno = 0;
        values[i - 4] = strtod(argv[i], &end);
        if (end == argv[i] || *end || errno || !isfinite(values[i - 4])) return 1;
    }
    TF_SessionOptions *opts = TF_NewSessionOptions();
    TF_Session *session = TF_NewSession(graph, opts, status);
    check(status);
    TF_Tensor *output = NULL;
    TF_SessionRun(session, NULL, &feed, &input, 1, &fetch, &output, 1, NULL, 0, NULL, status);
    check(status);
    if (TF_TensorType(output) != TF_DOUBLE || TF_NumDims(output) != 0 ||
        TF_TensorByteSize(output) != sizeof(double)) return 1;
    printf("%.17g\n", *(double *)TF_TensorData(output));
    TF_DeleteTensor(output);
    TF_DeleteTensor(input);
    TF_CloseSession(session, status);
    check(status);
    TF_DeleteSession(session, status);
    check(status);
    TF_DeleteSessionOptions(opts);
    TF_DeleteGraph(graph);
    TF_DeleteStatus(status);
    return 0;
}
