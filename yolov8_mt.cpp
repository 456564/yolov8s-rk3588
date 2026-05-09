// YOLOv8 C++ — 三核 NPU 并行性能测试
// 编译: bash build_yolo.sh  (自动编译)
// 用法: ./yolov8_mt model.rknn 100

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <thread>
#include <chrono>
#include <atomic>
#include <vector>
using namespace std;

#include "rknn_api.h"

const int IMG_SIZE = 640;
const int WARMUP = 5;

struct PerfCtx {
    int id;
    rknn_context ctx;
    atomic<long long> total_us{0};
    atomic<int> count{0};
    int loops;
    int stop;
};

static void worker(PerfCtx* p) {
    unsigned char blob[IMG_SIZE*IMG_SIZE*3];
    memset(blob, 128, sizeof(blob));

    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].size = sizeof(blob);
    inputs[0].buf = blob;
    rknn_inputs_set(p->ctx, 1, inputs);

    rknn_output outputs[9];
    memset(outputs, 0, sizeof(outputs));
    rknn_input_output_num io_num;
    rknn_query(p->ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    for (int i = 0; i < io_num.n_output; i++) {
        outputs[i].want_float = 1;
        outputs[i].index = i;
    }

    // warmup
    for (int i = 0; i < WARMUP; i++) {
        rknn_run(p->ctx, nullptr);
        rknn_outputs_get(p->ctx, io_num.n_output, outputs, nullptr);
        rknn_outputs_release(p->ctx, io_num.n_output, outputs);
    }

    // 模式1: rknn_run only (纯推理)
    while (p->count < p->loops) {
        auto t0 = chrono::steady_clock::now();
        rknn_run(p->ctx, nullptr);
        auto t1 = chrono::steady_clock::now();
        p->total_us += chrono::duration_cast<chrono::microseconds>(t1 - t0).count();
        p->count++;
    }

    // 模式2: 含 outputs_get 的也在末尾测
    auto t2 = chrono::steady_clock::now();
    for (int i = 0; i < 20; i++) {
        rknn_run(p->ctx, nullptr);
        rknn_outputs_get(p->ctx, io_num.n_output, outputs, nullptr);
        rknn_outputs_release(p->ctx, io_num.n_output, outputs);
    }
    auto t3 = chrono::steady_clock::now();
    auto with_get = chrono::duration_cast<chrono::microseconds>(t3 - t2).count() / 20;
    printf("  core%d: pure_infer=%.1fFPS, with_get=%.1fFPS\n", p->id,
           1e6/(p->total_us/p->count), 1e6/with_get);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.rknn> <loops>\n", argv[0]);
        return 1;
    }
    int loops = atoi(argv[2]);
    const int N = 3; // 三核

    vector<PerfCtx> ctxs(N);
    vector<thread> threads;

    for (int i = 0; i < N; i++) {
        ctxs[i].id = i;
        ctxs[i].loops = loops;
        int ret = rknn_init(&ctxs[i].ctx, (void*)argv[1], 0, 0, nullptr);
        if (ret < 0) {
            fprintf(stderr, "core %d init err=%d\n", i, ret);
            return 1;
        }
        rknn_set_core_mask(ctxs[i].ctx, i == 0 ? RKNN_NPU_CORE_0 :
                                        i == 1 ? RKNN_NPU_CORE_1 :
                                                 RKNN_NPU_CORE_2);
    }

    auto t0 = chrono::steady_clock::now();
    for (int i = 0; i < N; i++)
        threads.emplace_back(worker, &ctxs[i]);
    for (auto& t : threads) t.join();
    auto t1 = chrono::steady_clock::now();

    long long total_us = 0;
    int total_count = 0;
    for (int i = 0; i < N; i++) {
        printf("  core%d: %d loops, %.1f FPS\n", i,
               (int)ctxs[i].count,
               ctxs[i].count * 1e6 / ctxs[i].total_us);
        total_us += ctxs[i].total_us;
        total_count += ctxs[i].count;
    }

    auto wall = chrono::duration_cast<chrono::milliseconds>(t1 - t0).count();
    printf("total: %d inferences, wall %lldms, throughput %.1f FPS\n",
           total_count, (long long)wall, total_count * 1000.0 / wall);

    for (auto& c : ctxs) rknn_destroy(c.ctx);
    return 0;
}
