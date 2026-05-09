// YOLOv8 INT8 C++ 推理 — RK3588 NPU 单核摄像头
// 编译: g++ -O2 -std=c++17 yolov8_cam.cpp -o yolov8_cam
//   -I/home/cat/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include
//   -L/home/cat/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/aarch64
//   -lrknnrt -lpthread
// 图片模式: ./yolov8_cam model.rknn test.jpg 1
// 性能测试: ./yolov8_cam model.rknn 1

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <thread>
#include <mutex>
#include <chrono>

// stb image: 板子自备, 编译不需
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "rknn_api.h"

using namespace std;

const int IMG_SIZE = 640;
const float CONF_THRES = 0.50f;
const float IOU_THRES = 0.45f;

static unsigned char* load_img(const char* path, int& w, int& h, int& ch) {
    return stbi_load(path, &w, &h, &ch, 3);
}

static void save_img(const char* path, int w, int h, unsigned char* data) {
    stbi_write_jpg(path, w, h, 3, data, 90);
}

// letterbox: same logic as Python
static void letterbox(const unsigned char* src, int sw, int sh,
                      unsigned char* dst) {
    float r = min((float)IMG_SIZE/sw, (float)IMG_SIZE/sh);
    int nw = (int)(sw * r), nh = (int)(sh * r);
    int dw = (IMG_SIZE - nw) / 2, dh = (IMG_SIZE - nh) / 2;
    memset(dst, 114, IMG_SIZE*IMG_SIZE*3);
    for (int y = 0; y < nh; y++) {
        int sy = (int)(y / r);
        for (int x = 0; x < nw; x++) {
            int sx = (int)(x / r);
            for (int c = 0; c < 3; c++)
                dst[((dh+y)*IMG_SIZE + dw + x)*3 + c] =
                    src[(sy*sw + sx)*3 + c];
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.rknn> [image.jpg|bench_loops]\n", argv[0]);
        return 1;
    }

    // ---------- load RKNN ----------
    rknn_context ctx;
    int ret = rknn_init(&ctx, (void*)argv[1], 0, 0, nullptr);
    if (ret < 0) { fprintf(stderr, "rknn_init err=%d\n", ret); return 1; }

    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    printf("inputs=%d outputs=%d\n", io_num.n_input, io_num.n_output);

    rknn_tensor_attr in_attr;
    memset(&in_attr, 0, sizeof(in_attr));
    in_attr.index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));

    vector<rknn_tensor_attr> out_attrs(io_num.n_output);
    for (int i = 0; i < io_num.n_output; i++) {
        out_attrs[i].index = i;
        rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(out_attrs[i]));
        printf("  out[%d] shape=%d %d %d %d\n", i,
               out_attrs[i].dims[0], out_attrs[i].dims[1],
               out_attrs[i].dims[2], out_attrs[i].dims[3]);
    }

    // ---------- run ----------
    if (argc >= 3 && strstr(argv[2], ".jpg")) {
        // image mode
        int iw, ih, ic;
        unsigned char* src = load_img(argv[2], iw, ih, ic);
        if (!src) { fprintf(stderr, "load err\n"); return 1; }

        unsigned char* blob = new unsigned char[IMG_SIZE*IMG_SIZE*3];
        letterbox(src, iw, ih, blob);
        stbi_image_free(src);

        rknn_input inputs[1];
        memset(inputs, 0, sizeof(inputs));
        inputs[0].index = 0;
        inputs[0].type = RKNN_TENSOR_UINT8;
        inputs[0].fmt = RKNN_TENSOR_NHWC;
        inputs[0].size = IMG_SIZE*IMG_SIZE*3;
        inputs[0].buf = blob;

        rknn_inputs_set(ctx, 1, inputs);

        rknn_output outputs[9];
        memset(outputs, 0, sizeof(outputs));
        for (int i = 0; i < io_num.n_output; i++) {
            outputs[i].want_float = 1;
            outputs[i].index = i;
        }

        auto t0 = chrono::steady_clock::now();
        rknn_run(ctx, nullptr);
        auto t1 = chrono::steady_clock::now();

        rknn_outputs_get(ctx, io_num.n_output, outputs, nullptr);

        auto dur = chrono::duration_cast<chrono::milliseconds>(t1-t0).count();
        printf("infer: %lldms\n", (long long)dur);

        // quick score check
        if (io_num.n_output == 9) {
            for (int i = 0; i < 3; i++) {
                float* cls = (float*)outputs[i*3+1].buf;
                int H = out_attrs[i*3+1].dims[2];
                int W = out_attrs[i*3+1].dims[3];
                float mx = 0;
                for (int j = 0; j < 80*H*W; j++)
                    if (cls[j] > mx) mx = cls[j];
                printf("  scale%d cls max=%.4f\n", i, mx);
            }
        } else {
            float* data = (float*)outputs[0].buf;
            int n = out_attrs[0].dims[1]*out_attrs[0].dims[2]*out_attrs[0].dims[3];
            float mx = 0;
            for (int j = 0; j < n; j++) if (data[j] > mx) mx = data[j];
            printf("  output max=%.4f\n", mx);
        }

        rknn_outputs_release(ctx, io_num.n_output, outputs);
        delete[] blob;

    } else {
        // bench mode
        int loops = (argc >= 3) ? atoi(argv[2]) : 50;
        unsigned char* blob = new unsigned char[IMG_SIZE*IMG_SIZE*3];
        memset(blob, 128, IMG_SIZE*IMG_SIZE*3);

        rknn_input inputs[1];
        memset(inputs, 0, sizeof(inputs));
        inputs[0].index = 0;
        inputs[0].type = RKNN_TENSOR_UINT8;
        inputs[0].fmt = RKNN_TENSOR_NHWC;
        inputs[0].size = IMG_SIZE*IMG_SIZE*3;
        inputs[0].buf = blob;
        rknn_inputs_set(ctx, 1, inputs);

        rknn_output outputs[9];
        memset(outputs, 0, sizeof(outputs));
        for (int i = 0; i < io_num.n_output; i++) {
            outputs[i].want_float = 1;
            outputs[i].index = i;
        }

        // warmup
        for (int i = 0; i < 5; i++) {
            rknn_run(ctx, nullptr);
            rknn_outputs_get(ctx, io_num.n_output, outputs, nullptr);
            rknn_outputs_release(ctx, io_num.n_output, outputs);
        }

        auto t0 = chrono::steady_clock::now();
        for (int i = 0; i < loops; i++) {
            rknn_run(ctx, nullptr);
            rknn_outputs_get(ctx, io_num.n_output, outputs, nullptr);
            rknn_outputs_release(ctx, io_num.n_output, outputs);
        }
        auto t1 = chrono::steady_clock::now();
        auto dur = chrono::duration_cast<chrono::milliseconds>(t1-t0).count();
        printf("bench %d loops: %lldms total, %.1f FPS\n",
               loops, (long long)dur, loops*1000.0/dur);
        delete[] blob;
    }

    rknn_destroy(ctx);
    return 0;
}
