// YOLOv8s C++ — RGA预处理 + NPU CORE_ALL + 检测到人存图
// 架构: 采集线程 → RGA(YUYV→BGR+resize+letterbox) → NPU CORE_ALL推断 → 存JPEG
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <vector>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <linux/videodev2.h>
#include <pthread.h>
#include <dlfcn.h>
#include <rga/RgaApi.h>
#ifdef USE_OPENCV
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#endif
using namespace std;

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"
#include "rknn_api.h"

const int MODEL_W = 640, MODEL_H = 640;
const float CONF_THRES = 0.45f;
const float IOU_THRES  = 0.45f;
const int NUM_CLASSES  = 80;
const int WARMUP       = 5;
const int SAVE_W       = 640; // 存图分辨率

// ─── 队列 ────────────────────────────────────────
template<typename T>
class Queue {
    queue<T> q; mutex m; condition_variable cv; bool closed = false;
public:
    void push(T v) { { lock_guard<mutex> lk(m); q.push(v); } cv.notify_one(); }
    T pop() { unique_lock<mutex> lk(m); cv.wait(lk, [this]{return !q.empty()||closed;});
        if (q.empty()) return T(); T v = q.front(); q.pop(); return v; }
    void close() { lock_guard<mutex> lk(m); closed = true; cv.notify_all(); }
};

// ─── 数据结构 ───────────────────────────────────
struct RawFrame { int id; unsigned char* data; size_t len; int w, h; };
struct Detection { float x1, y1, x2, y2, score; int cls; };
struct Result { int frame_id; vector<Detection> dets; };

// ─── RGA 预处理 ──────────────────────────────────
struct RgaCtx {
    void* handle = nullptr;
    int (*init)() = nullptr;
    void (*deinit)() = nullptr;
    int (*blit)(rga_info_t*, rga_info_t*, rga_info_t*) = nullptr;

    bool load() {
        handle = dlopen("librga.so", RTLD_LAZY);
        if (!handle) { fprintf(stderr, "dlopen librga.so failed\n"); return false; }
        init   = (int(*)())dlsym(handle, "c_RkRgaInit");
        deinit = (void(*)())dlsym(handle, "c_RkRgaDeInit");
        blit   = (int(*)(rga_info_t*,rga_info_t*,rga_info_t*))dlsym(handle, "c_RkRgaBlit");
        if (!init || !deinit || !blit) { fprintf(stderr, "dlsym RGA failed\n"); return false; }
        int ret = init();
        if (ret != 0) { fprintf(stderr, "RGA init failed ret=%d (try: sudo chmod 666 /dev/rga)\n", ret); return false; }
        ready = true;
        return true;
    }
    ~RgaCtx() { if (handle) { dlclose(handle); handle = nullptr; } }

    bool ready = false;

    // YUYV → BGR + resize + letterbox (回退CPU如果RGA失败)
    void preprocess(const unsigned char* yuyv, int sw, int sh, unsigned char* dst) {
        float r = min((float)MODEL_W / sw, (float)MODEL_H / sh);
        int nw = (int)(sw * r), nh = (int)(sh * r);
        int dw = (MODEL_W - nw) / 2, dh = (MODEL_H - nh) / 2;
        memset(dst, 114, MODEL_W * MODEL_H * 3);

        if (ready) {
            rga_info_t src = {}, dst_info = {};
            src.fd = -1; src.mmuFlag = 1; src.virAddr = (void*)yuyv;
            dst_info.fd = -1; dst_info.mmuFlag = 1; dst_info.virAddr = dst;
            dst_info.nn.nn_flag = 0;
            rga_set_rect(&src.rect, 0, 0, sw, sh, sw*2, sh, RK_FORMAT_YUYV_422);
            rga_set_rect(&dst_info.rect, dw, dh, nw, nh, MODEL_W, MODEL_H, RK_FORMAT_RGB_888);
            int ret = blit(&src, &dst_info, NULL);
            if (ret == 0) return;
            // 失败一次就切CPU
            static bool warned = false;
            if (!warned) { fprintf(stderr, "RGA blit failed, fallback CPU\n"); warned = true; }
            ready = false;
        }
        // CPU fallback: YUYV→BGR + nearest resize
        for (int y = 0; y < nh; y++) {
            int sy = (int)(y / r);
            for (int x = 0; x < nw; x++) {
                int sx = (int)(x / r);
                const unsigned char* yuyvp = yuyv + sy*sw*2 + (sx & ~1)*2;
                int y0 = yuyvp[0], u = yuyvp[1]-128, y1 = yuyvp[2], v = yuyvp[3]-128;
                #define CLP(v) ((v)<0?0:((v)>255?255:(v)))
                unsigned char* d = dst + ((dh+y)*MODEL_W + dw + x)*3;
                d[0] = CLP(y0 + ((1436*v)>>10)); d[1] = CLP(y0 - ((352*u+731*v)>>10)); d[2] = CLP(y0 + ((1814*u)>>10));
            }
        }
    }
};

// ─── YOLOv8 后处理 ──────────────────────────────
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

static float iou(const Detection& a, const Detection& b) {
    float x1 = fmax(a.x1, b.x1), y1 = fmax(a.y1, b.y1);
    float x2 = fmin(a.x2, b.x2), y2 = fmin(a.y2, b.y2);
    float inter = fmax(0.0f, x2 - x1) * fmax(0.0f, y2 - y1);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

static vector<Detection> nms(vector<Detection>& boxes, float iou_thres) {
    sort(boxes.begin(), boxes.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
    vector<Detection> result;
    int n = (int)boxes.size();
    vector<bool> removed(n, false);
    for (int i = 0; i < n; i++) {
        if (removed[i]) continue;
        result.push_back(boxes[i]);
        for (int j = i + 1; j < n; j++) {
            if (removed[j]) continue;
            if (iou(boxes[i], boxes[j]) > iou_thres) removed[j] = true;
        }
    }
    return result;
}

static vector<Detection> postprocess_9out(rknn_output* outputs, rknn_tensor_attr* out_attrs,
                                           bool need_sigmoid, float ratio, int dw, int dh) {
    int strides[3] = {8, 16, 32};
    vector<Detection> all; all.reserve(256);
    for (int s = 0; s < 3; s++) {
        int bbox_idx = s * 3 + 0, cls_idx = s * 3 + 1;
        int H = out_attrs[bbox_idx].dims[2], W = out_attrs[bbox_idx].dims[3];
        float* bd = (float*)outputs[bbox_idx].buf;
        float* cd = (float*)outputs[cls_idx].buf;
        int stride = strides[s], area = H * W;

        for (int gy = 0; gy < H; gy++) {
            for (int gx = 0; gx < W; gx++) {
                int idx = gy * W + gx;
                float mc = 0; int ci = 0;
                for (int c = 0; c < 80; c++) {
                    float sc = cd[c * area + idx];
                    if (need_sigmoid) sc = sigmoid_f(sc);
                    if (sc > mc) { mc = sc; ci = c; }
                }
                if (mc < CONF_THRES) continue;
                // DFL argmax
                auto dm = [&](int c0){ int bk=0; float mv=bd[c0*area+idx]; for(int k=1;k<16;k++){ float v=bd[(c0+k)*area+idx]; if(v>mv){mv=v;bk=k;} } return (float)bk; };
                float cx = (dm(0)  + gx) * stride, cy = (dm(16) + gy) * stride;
                float bw = dm(32) * stride, bh = dm(48) * stride;
                float x1 = ((cx - bw*0.5f) - dw) / ratio;
                float y1 = ((cy - bh*0.5f) - dh) / ratio;
                float x2 = ((cx + bw*0.5f) - dw) / ratio;
                float y2 = ((cy + bh*0.5f) - dh) / ratio;
                all.push_back({x1, y1, x2, y2, mc, ci});
            }
        }
    }
    return nms(all, IOU_THRES);
}

// ─── V4L2 ────────────────────────────────────────
struct V4L2Cap {
    int fd = -1; vector<void*> bufs; size_t buf_len = 0; int nbuf = 0; int cap_w, cap_h;
    ~V4L2Cap() { for (auto b : bufs) munmap(b, buf_len); if (fd >= 0) close(fd); }
    bool open_dev(const char* path, int w, int h) {
        fd = ::open(path, O_RDWR); if (fd < 0) return false;
        v4l2_format fmt = {};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE; fmt.fmt.pix.width = w; fmt.fmt.pix.height = h;
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV; fmt.fmt.pix.field = V4L2_FIELD_ANY;
        if (ioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
            fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
            if (ioctl(fd, VIDIOC_S_FMT, &fmt) < 0) { close(fd); fd=-1; return false; }
        }
        v4l2_requestbuffers req = {}; req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        req.memory = V4L2_MEMORY_MMAP; req.count = 2;
        if (ioctl(fd, VIDIOC_REQBUFS, &req) < 0) { close(fd); fd=-1; return false; }
        nbuf = req.count;
        for (int i = 0; i < nbuf; i++) {
            v4l2_buffer buf = {}; buf.type = req.type; buf.memory = V4L2_MEMORY_MMAP; buf.index = i;
            ioctl(fd, VIDIOC_QUERYBUF, &buf); buf_len = buf.length;
            bufs.push_back(mmap(NULL, buf.length, PROT_READ|PROT_WRITE, MAP_SHARED, fd, buf.m.offset));
            ioctl(fd, VIDIOC_QBUF, &buf);
        }
        int typ = req.type; ioctl(fd, VIDIOC_STREAMON, &typ);
        cap_w = w; cap_h = h; printf("V4L2 %s %dx%d\n", path, w, h); return true;
    }
    RawFrame* grab(int id) {
        v4l2_buffer buf = {}; buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE; buf.memory = V4L2_MEMORY_MMAP;
        if (ioctl(fd, VIDIOC_DQBUF, &buf) < 0) return nullptr;
        auto* f = new RawFrame(); f->id = id; f->w = cap_w; f->h = cap_h; f->len = buf.bytesused;
        f->data = new unsigned char[buf.bytesused]; memcpy(f->data, bufs[buf.index], buf.bytesused);
        ioctl(fd, VIDIOC_QBUF, &buf);
        return f;
    }
};

// ─── NPU core ────────────────────────────────────
struct NpuCtx {
    rknn_context ctx = 0; rknn_input_output_num io_num = {};
    vector<rknn_tensor_attr> out_attrs;
    unsigned char* blob = nullptr;
    atomic<long long> total_us{0}; atomic<int> n_frames{0};

    bool init(const char* path) {
        if (rknn_init(&ctx, (void*)path, 0, 0, nullptr) < 0) { fprintf(stderr, "rknn_init failed\n"); return false; }
        rknn_set_core_mask(ctx, RKNN_NPU_CORE_0);  // 单核, 如需压测用bench模式3核数据并行
        rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
        printf("NPU: in=%d out=%d\n", io_num.n_input, io_num.n_output);
        out_attrs.resize(io_num.n_output);
        for (int i = 0; i < io_num.n_output; i++) {
            out_attrs[i].index = i;
            rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(rknn_tensor_attr));
            printf("  out[%d]: dims=[%d,%d,%d,%d] type=%d\n", i,
                   out_attrs[i].dims[0], out_attrs[i].dims[1], out_attrs[i].dims[2], out_attrs[i].dims[3], out_attrs[i].type);
        }
        blob = new unsigned char[MODEL_W*MODEL_H*3]; memset(blob, 128, MODEL_W*MODEL_H*3);
        // 设置输入
        rknn_input in[1]; memset(in, 0, sizeof(in));
        in[0].index = 0; in[0].type = RKNN_TENSOR_UINT8; in[0].fmt = RKNN_TENSOR_NHWC;
        in[0].size = MODEL_W*MODEL_H*3; in[0].buf = blob;
        rknn_inputs_set(ctx, 1, in);
        // warmup
        rknn_output outs[io_num.n_output]; memset(outs, 0, sizeof(outs));
        for (int i = 0; i < io_num.n_output; i++) { outs[i].want_float = 1; outs[i].index = i; }
        for (int i = 0; i < WARMUP; i++) {
            rknn_run(ctx, nullptr);
            rknn_outputs_get(ctx, io_num.n_output, outs, nullptr);
            rknn_outputs_release(ctx, io_num.n_output, outs);
        }
        printf("NPU warmup done\n");
        return true;
    }
    ~NpuCtx() { if (blob) delete[] blob; if (ctx) rknn_destroy(ctx); }

    Result infer(const unsigned char* bgr_blob, float ratio, int dw, int dh) {
        Result r; auto t0 = chrono::steady_clock::now();
        memcpy(blob, bgr_blob, MODEL_W*MODEL_H*3);  // 拷贝预处理结果

        rknn_run(ctx, nullptr);
        rknn_output outs[io_num.n_output]; memset(outs, 0, sizeof(outs));
        for (int i = 0; i < io_num.n_output; i++) { outs[i].want_float = 1; outs[i].index = i; }
        rknn_outputs_get(ctx, io_num.n_output, outs, nullptr);

        bool need_sigmoid = (out_attrs[0].type != 2);
        r.dets = postprocess_9out(outs, out_attrs.data(), need_sigmoid, ratio, dw, dh);
        rknn_outputs_release(ctx, io_num.n_output, outs);

        auto dur = chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - t0).count();
        total_us += dur; r.frame_id = ++n_frames;
        if (n_frames % 30 == 0)
            printf("  infer+post %.1fms avg=%.1fms (%.1f FPS)\n",
                   dur/1000.0, (total_us/n_frames)/1000.0, n_frames*1e6/total_us);
        return r;
    }
};

// ─── Main ────────────────────────────────────────
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <model.rknn> [video video.mp4|save_dir]\n", argv[0]); return 1; }

    bool video_mode = false;
    const char* video_path = nullptr;
    if (argc >= 3 && strcmp(argv[2], "video") == 0 && argc >= 4) {
#ifdef USE_OPENCV
        video_mode = true; video_path = argv[3];
#else
        fprintf(stderr, "video mode needs OpenCV (re-run: cp -r /tmp/ocv/usr/include/opencv4/opencv2 3rd/opencv/)\n");
        return 1;
#endif
    }
    const char* save_dir = video_mode ? "/tmp/yolo_detect" : ((argc >= 3) ? argv[2] : "/tmp/yolo_detect");
    mkdir(save_dir, 0755);

    RgaCtx rga; rga.load();  // 失败也继续(CPU回退)
    NpuCtx npu;  if (!npu.init(argv[1])) return 1;

    // 获取源尺寸
    int src_w = 640, src_h = 480;
#ifdef USE_OPENCV
    if (video_mode) {
        cv::VideoCapture vcap(video_path);
        if (!vcap.isOpened()) { fprintf(stderr, "Cannot open %s\n", video_path); return 1; }
        src_w = (int)vcap.get(cv::CAP_PROP_FRAME_WIDTH);
        src_h = (int)vcap.get(cv::CAP_PROP_FRAME_HEIGHT);
        printf("Video: %s %dx%d %.0ffps\n", video_path, src_w, src_h, vcap.get(cv::CAP_PROP_FPS));
    }
#endif

    V4L2Cap cam;
    if (!video_mode) {
        if (!cam.open_dev("/dev/video1", 640, 480) && !cam.open_dev("/dev/video0", 640, 480)) {
            fprintf(stderr, "No cam\n"); return 1;
        }
    }

    unsigned char* bgr_blob = new unsigned char[MODEL_W*MODEL_H*3];
    unsigned char* save_jpg = new unsigned char[src_w*src_h*3];

    Queue<RawFrame*> cap_q;
    atomic<int> fid{0}, saved{0};
    atomic<bool> quit{false};

    printf("%s mode. Ctrl+C to stop.\n", video_mode ? "Video" : "Camera");

    // 采集线程
    thread cap_t([&]() {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(6, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

#ifdef USE_OPENCV
        if (video_mode) {
            cv::VideoCapture vcap(video_path);
            cv::Mat bgr;
            while (!quit) {
                if (!vcap.read(bgr)) break;
                auto* f = new RawFrame(); f->id = fid++; f->w = bgr.cols; f->h = bgr.rows;
                f->len = bgr.total() * bgr.elemSize();
                f->data = new unsigned char[f->len];
                memcpy(f->data, bgr.data, f->len);
                cap_q.push(f);
            }
        } else
#endif
        {
            while (!quit) {
                RawFrame* f = cam.grab(fid++);
                if (!f) break;
                cap_q.push(f);
            }
        }
        cap_q.close();
    });

    // 推理线程
    thread inf_t([&]() {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(4, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        while (true) {
            RawFrame* f = cap_q.pop();
            if (!f) break;

            float r = min((float)MODEL_W/f->w, (float)MODEL_H/f->h);
            int nw = (int)(f->w*r), nh = (int)(f->h*r);
            int dw = (MODEL_W-nw)/2, dh = (MODEL_H-nh)/2;

#ifdef USE_OPENCV
            if (video_mode) {
                memset(bgr_blob, 114, MODEL_W*MODEL_H*3);
                for (int y = 0; y < nh; y++) {
                    int sy = (int)(y/r);
                    for (int x = 0; x < nw; x++) {
                        int sx = (int)(x/r);
                        unsigned char* d = bgr_blob + ((dh+y)*MODEL_W + dw + x)*3;
                        const unsigned char* s = f->data + (sy*f->w + sx)*3;
                        d[0]=s[2]; d[1]=s[1]; d[2]=s[0];
                    }
                }
            } else
#endif
            {
                rga.preprocess(f->data, f->w, f->h, bgr_blob);
            }

            Result res = npu.infer(bgr_blob, r, dw, dh);

            // 有人就存图
            bool hp = false;
            for (auto& d : res.dets) if (d.cls == 0) { hp = true; break; }
            if (hp) {
                unsigned char* src_rgb = nullptr;
#ifdef USE_OPENCV
                if (video_mode) {
                    src_rgb = f->data;
                } else
#endif
                {
                    // YUYV→BGR CPU
                    memset(save_jpg, 0, f->w*f->h*3);
                    for (int y = 0; y < f->h; y++) {
                        const unsigned char* s = f->data + y*f->w*2;
                        unsigned char* d = save_jpg + y*f->w*3;
                        for (int x = 0; x < f->w; x+=2) {
                            int y0=s[0],u=s[1]-128,y1=s[2],v=s[3]-128; s+=4;
                            d[0]=min(255,max(0,y0+((1814*u)>>10)));
                            d[1]=min(255,max(0,y0-((352*u+731*v)>>10)));
                            d[2]=min(255,max(0,y0+((1436*v)>>10)));
                            d[3]=min(255,max(0,y1+((1814*u)>>10)));
                            d[4]=min(255,max(0,y1-((352*u+731*v)>>10)));
                            d[5]=min(255,max(0,y1+((1436*v)>>10)));
                            d+=6;
                        }
                    }
                    src_rgb = save_jpg;
                }
                for (auto& d : res.dets) {
                    int x1=max(0,(int)d.x1), y1=max(0,(int)d.y1), x2=min(f->w-1,(int)d.x2), y2=min(f->h-1,(int)d.y2);
                    for (int x=x1;x<=x2;x++) {
                        if(y1>=0&&y1<f->h){int o=(y1*f->w+x)*3;src_rgb[o]=0;src_rgb[o+1]=255;src_rgb[o+2]=0;}
                        if(y2>=0&&y2<f->h){int o=(y2*f->w+x)*3;src_rgb[o]=0;src_rgb[o+1]=255;src_rgb[o+2]=0;}
                    }
                    for(int y=y1;y<=y2;y++){
                        if(x1>=0&&x1<f->w){int o=(y*f->w+x1)*3;src_rgb[o]=0;src_rgb[o+1]=255;src_rgb[o+2]=0;}
                        if(x2>=0&&x2<f->w){int o=(y*f->w+x2)*3;src_rgb[o]=0;src_rgb[o+1]=255;src_rgb[o+2]=0;}
                    }
                }
                char path[256]; snprintf(path, sizeof(path), "%s/frame_%06d.jpg", save_dir, f->id);
                stbi_write_jpg(path, f->w, f->h, 3, src_rgb, 85);
                int n = ++saved;
                printf("  [SAVED %d] frame#%d: %d person(s) → %s\n", n, f->id, (int)res.dets.size(), path);
            }
            delete[] f->data; delete f;
        }
    });

    cap_t.join(); quit = true; inf_t.join();
    delete[] bgr_blob; delete[] save_jpg;
    printf("Done. %d frames, %d saved.\n", (int)fid, (int)saved);
    return 0;
}
