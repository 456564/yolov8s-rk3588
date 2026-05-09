// YOLOv8s MJPEG流 — 无人机人像检测
// 架构: V4L2采集 → NPU推断 → JPEG编码 → HTTP MJPEG流
// 浏览器访问 http://板子IP:8080/ 看实时画面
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
#include <sys/socket.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <linux/videodev2.h>
#include <pthread.h>
#include <dlfcn.h>
#include <rga/RgaApi.h>
using namespace std;

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"
#include "rknn_api.h"

const int MODEL_W = 640, MODEL_H = 640;
const float CONF_THRES = 0.5f;
const float IOU_THRES  = 0.3f;
const int NUM_CLASSES  = 80;
const int WARMUP       = 5;

// ─── 简易HTTP/MJPEG服务 ─────────────────────────
struct MjpegServer {
    int listen_fd = -1;
    vector<int> clients;
    mutex mtx;
    vector<unsigned char> latest_jpg;
    atomic<bool> stop_accept{false};
    // 显示缓冲(主线程写, send线程读)
    mutex disp_mtx;
    vector<unsigned char> disp_buf;
    int disp_w=0, disp_h=0;
    atomic<bool> has_disp{false};
    atomic<bool> quit_send{false};

    bool start(int port) {
        listen_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) { perror("socket"); return false; }
        int opt = 1; setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr = {}; addr.sin_family = AF_INET; addr.sin_port = htons(port);
        addr.sin_addr.s_addr = INADDR_ANY;
        if (bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) < 0) { perror("bind"); return false; }
        listen(listen_fd, 3);
        fcntl(listen_fd, F_SETFL, O_NONBLOCK);  // 非阻塞accept
        printf("MJPEG: http://0.0.0.0:%d/\n", port);
        return true;
    }

    void accept_clients() {
        while (!stop_accept) {
            int fd = accept(listen_fd, nullptr, nullptr);
            if (fd < 0) { usleep(100000); continue; }
            const char* hdr = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=FRAME\r\nConnection: close\r\n\r\n";
            send(fd, hdr, strlen(hdr), MSG_NOSIGNAL);
            timeval tv{0, 100000};  // 100ms超时
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            lock_guard<mutex> lk(mtx);
            clients.push_back(fd);
        }
    }

    // JPEG编码+发送线程
    void start_send_thread() {
        thread([this]() {
            while (!quit_send) {
                if (!has_disp.exchange(false)) { usleep(5000); continue; }
                // 拷贝显示缓冲
                disp_mtx.lock();
                if (disp_buf.empty() || disp_w <= 0) { disp_mtx.unlock(); continue; }
                vector<unsigned char> frame = disp_buf;
                int fw = disp_w, fh = disp_h;
                disp_mtx.unlock();
                // JPEG编码
                vector<unsigned char> jpg;
                stbi_write_jpg_to_func([](void* c,void* d,int s){((vector<unsigned char>*)c)->insert(((vector<unsigned char>*)c)->end(),(unsigned char*)d,(unsigned char*)d+s);},
                                       &jpg, fw, fh, 3, frame.data(), 80);
                if (jpg.empty()) continue;
                // 推送
                lock_guard<mutex> lk(mtx);
                latest_jpg.swap(jpg);
                send_frame_locked();
            }
        }).detach();
    }

    void send_frame_locked() {
        if (latest_jpg.empty()) return;
        char hdr[128]; int hl = snprintf(hdr, sizeof(hdr), "--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n", (int)latest_jpg.size());
        for (int i = (int)clients.size()-1; i >= 0; i--) {
            int ret = ::send(clients[i], hdr, hl, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (ret <= 0) { close(clients[i]); clients.erase(clients.begin()+i); continue; }
            ret = ::send(clients[i], latest_jpg.data(), latest_jpg.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
            if (ret <= 0) { close(clients[i]); clients.erase(clients.begin()+i); continue; }
            ::send(clients[i], "\r\n", 2, MSG_NOSIGNAL | MSG_DONTWAIT);
        }
    }

    ~MjpegServer() {
        stop_accept = true;
        lock_guard<mutex> lk(mtx);
        for (int fd : clients) close(fd);
        if (listen_fd >= 0) close(listen_fd);
    }
};

// ─── RGA resize ──────────────────────────────────
struct RgaResizer {
    void* h=nullptr;int(*blt)(rga_info_t*,rga_info_t*,rga_info_t*)=nullptr;bool ok=false;
    bool load(){h=dlopen("librga.so",RTLD_LAZY);if(!h)return false;
        auto f=(int(*)())dlsym(h,"c_RkRgaInit");if(!f||f()!=0){dlclose(h);return false;}
        blt=(int(*)(rga_info_t*,rga_info_t*,rga_info_t*))dlsym(h,"c_RkRgaBlit");
        if(!blt){dlclose(h);return false;}
        ok=true;return true;}
    ~RgaResizer(){if(h)dlclose(h);}
    bool resize(unsigned char*src,int sw,int sh,unsigned char*dst,int dw,int dh,int nw,int nh){
        if(!ok)return false;
        rga_info_t s={},d={};s.fd=-1;s.mmuFlag=1;s.virAddr=src;
        d.fd=-1;d.mmuFlag=1;d.virAddr=dst;d.nn.nn_flag=0;
        rga_set_rect(&s.rect,0,0,sw,sh,sw,sh,RK_FORMAT_RGB_888);
        rga_set_rect(&d.rect,dw,dh,nw,nh,MODEL_W,MODEL_H,RK_FORMAT_RGB_888);
        return blt(&s,&d,nullptr)==0;
    }
};

// ─── 数据结构 ───────────────────────────────────
struct Detection { float x1, y1, x2, y2, score; int cls; };

// ─── 8×8 点阵字(0-9 F P S : . ) ────────────────
static unsigned char font8[][8] = {
    {0x3C,0x66,0x66,0x66,0x66,0x66,0x66,0x3C}, // 0
    {0x18,0x38,0x18,0x18,0x18,0x18,0x18,0x3C}, // 1
    {0x3C,0x66,0x06,0x0C,0x18,0x30,0x60,0x7E}, // 2
    {0x3C,0x66,0x06,0x1C,0x06,0x06,0x66,0x3C}, // 3
    {0x0C,0x1C,0x3C,0x6C,0xFE,0x0C,0x0C,0x1E}, // 4
    {0x7E,0x60,0x7C,0x06,0x06,0x06,0x66,0x3C}, // 5
    {0x3C,0x66,0x60,0x7C,0x66,0x66,0x66,0x3C}, // 6
    {0x7E,0x06,0x06,0x0C,0x18,0x30,0x30,0x30}, // 7
    {0x3C,0x66,0x66,0x3C,0x66,0x66,0x66,0x3C}, // 8
    {0x3C,0x66,0x66,0x66,0x3E,0x06,0x66,0x3C}, // 9
    {0xFE,0xC0,0xC0,0xFC,0xC0,0xC0,0xC0,0xC0}, // F[10]
    {0x7C,0xC6,0xC0,0x7C,0x06,0x06,0xC6,0x7C}, // P[11]
    {0x7C,0xC6,0x60,0x38,0x0C,0x06,0xC6,0x7C}, // S[12]
    {0x00,0x00,0x18,0x18,0x00,0x18,0x18,0x00}, // :[13]
    {0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00}, // .[14]
    {0x00,0x00,0x00,0x00,0x7E,0x00,0x00,0x00}, // -[15]
};
static int fch(char c){if(c>='0'&&c<='9')return c-'0';if(c=='F')return 10;if(c=='P')return 11;if(c=='S')return 12;if(c==':')return 13;if(c=='.')return 14;if(c=='-')return 15;return 0;}
static void draw_str(unsigned char* img,int iw,int ih, int x,int y,const char*s, unsigned char r,unsigned char g,unsigned char b){
    while(*s){int idx=fch(*s);unsigned char*gly=font8[idx];
        for(int row=0;row<8;row++){unsigned char line=gly[row];
            for(int col=0;col<8;col++)if(line&(1<<(7-col))){
                int px=(y+row)*iw+(x+col);if(px>=0&&px<iw*ih){img[px*3]=b;img[px*3+1]=g;img[px*3+2]=r;}}}
        x+=8;s++;
    }
}

// ─── YUYV → RGB ────────────────────────────────
static inline uint8_t cl(int v) { return v<0?0:(v>255?255:v); }
static void yuyv_to_rgb(const unsigned char* y, unsigned char* r, int w, int h) {
    for (int i = 0; i < w*h; i += 2) {
        int y0=y[0], u=y[1]-128, y1=y[2], v=y[3]-128; y+=4;
        r[0]=cl(y0+((1436*v)>>10)); r[1]=cl(y0-((352*u+731*v)>>10)); r[2]=cl(y0+((1814*u)>>10));
        r[3]=cl(y1+((1436*v)>>10)); r[4]=cl(y1-((352*u+731*v)>>10)); r[5]=cl(y1+((1814*u)>>10));
        r+=6;
    }
}

// ─── YOLOv8 后处理 ──────────────────────────────
static inline float sigf(float x) { return 1.0f/(1.0f+expf(-x)); }
static float iou_calc(const Detection& a, const Detection& b) {
    float x1=fmax(a.x1,b.x1), y1=fmax(a.y1,b.y1), x2=fmin(a.x2,b.x2), y2=fmin(a.y2,b.y2);
    float inter=fmax(0.f,x2-x1)*fmax(0.f,y2-y1);
    return inter/((a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-inter+1e-6f);
}
static vector<Detection> nms(vector<Detection>& b, float t) {
    sort(b.begin(),b.end(),[](const Detection& a,const Detection& b){return a.score>b.score;});
    vector<Detection> r; int n=(int)b.size(); vector<bool> rm(n,false);
    for(int i=0;i<n;i++){if(rm[i])continue;r.push_back(b[i]);
        for(int j=i+1;j<n;j++){if(rm[j])continue;if(iou_calc(b[i],b[j])>t)rm[j]=true;}}
    return r;
}

static vector<Detection> postprocess(rknn_output* outs, rknn_tensor_attr* attrs,
                                      bool need_sig, float ratio, int dw, int dh) {
    int strides[3]={8,16,32}; vector<Detection> all; all.reserve(128);
    for(int s=0;s<3;s++){
        int bi=s*3,ci=s*3+1, H=attrs[bi].dims[2], W=attrs[bi].dims[3];
        float *bd=(float*)outs[bi].buf, *cd=(float*)outs[ci].buf;
        int stride=strides[s], area=H*W;
        for(int gy=0;gy<H;gy++) for(int gx=0;gx<W;gx++){
            int idx=gy*W+gx; float mc=0; int cid=0;
            for(int c=0;c<80;c++){float sc=cd[c*area+idx];if(need_sig)sc=sigf(sc);if(sc>mc){mc=sc;cid=c;}}
            if(mc<CONF_THRES)continue;
            // 标准YOLOv8 DFL: left/top/right/bottom → cxcywh
            auto dfl=[&](int c0){float mx=bd[c0*area+idx];for(int k=1;k<16;k++){float v=bd[(c0+k)*area+idx];if(v>mx)mx=v;}
                float sum=0,acc=0;for(int k=0;k<16;k++){float v=expf(bd[(c0+k)*area+idx]-mx);sum+=v;acc+=v*k;}return acc/sum;};
            float lft=dfl(0)*stride, top=dfl(16)*stride, rgt=dfl(32)*stride, bot=dfl(48)*stride;
            float ax=(gx+.5f)*stride, ay=(gy+.5f)*stride;
            float cx=(ax-lft+ax+rgt)*.5f, cy=(ay-top+ay+bot)*.5f;
            float bw=rgt+lft, bh=bot+top;
            float x1=((cx-bw*.5f)-dw)/ratio, y1=((cy-bh*.5f)-dh)/ratio;
            float x2=((cx+bw*.5f)-dw)/ratio, y2=((cy+bh*.5f)-dh)/ratio;
            all.push_back({x1,y1,x2,y2,mc,cid});
        }
    }
    int before=(int)all.size();
    auto result=nms(all,IOU_THRES);
    static int nms_dbg=0;
    if(nms_dbg++<5)printf("  NMS: %d→%d boxes (iou=%.2f conf=%.2f)\n",before,(int)result.size(),IOU_THRES,CONF_THRES);
    return result;
}

// ─── V4L2 ───────────────────────────────────────
struct V4L2 {
    int fd=-1; vector<void*> bufs; size_t blen=0; int nb=0, w=0, h=0;
    ~V4L2(){for(auto b:bufs)munmap(b,blen);if(fd>=0)close(fd);}
    bool open_dev(const char* p, int rw, int rh){
        fd=::open(p,O_RDWR);if(fd<0)return false;
        v4l2_format fmt={};fmt.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width=rw;fmt.fmt.pix.height=rh;fmt.fmt.pix.pixelformat=V4L2_PIX_FMT_YUYV;fmt.fmt.pix.field=V4L2_FIELD_ANY;
        if(ioctl(fd,VIDIOC_S_FMT,&fmt)<0){close(fd);fd=-1;return false;}
        v4l2_requestbuffers req={};req.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;req.memory=V4L2_MEMORY_MMAP;req.count=2;
        if(ioctl(fd,VIDIOC_REQBUFS,&req)<0){close(fd);fd=-1;return false;}
        nb=req.count;
        for(int i=0;i<nb;i++){v4l2_buffer b={};b.type=req.type;b.memory=V4L2_MEMORY_MMAP;b.index=i;
            ioctl(fd,VIDIOC_QUERYBUF,&b);blen=b.length;
            bufs.push_back(mmap(NULL,b.length,PROT_READ|PROT_WRITE,MAP_SHARED,fd,b.m.offset));
            ioctl(fd,VIDIOC_QBUF,&b);}
        int t=req.type;ioctl(fd,VIDIOC_STREAMON,&t);
        w=rw;h=rh;printf("V4L2 %s %dx%d\n",p,w,h);return true;
    }
    unsigned char* grab(){
        v4l2_buffer b={};b.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;b.memory=V4L2_MEMORY_MMAP;
        if(ioctl(fd,VIDIOC_DQBUF,&b)<0)return nullptr;
        auto* f=new unsigned char[b.bytesused];memcpy(f,bufs[b.index],b.bytesused);
        ioctl(fd,VIDIOC_QBUF,&b);return f;
    }
};

// ─── Main ───────────────────────────────────────
int main(int argc, char** argv) {
    if(argc<2){fprintf(stderr,"Usage: %s <model.rknn> [port]\n",argv[0]);return 1;}
    int port = (argc>=3) ? atoi(argv[2]) : 8080;

    // Camera
    V4L2 cam; if(!cam.open_dev("/dev/video1",640,480)&&!cam.open_dev("/dev/video0",640,480)){fprintf(stderr,"No cam\n");return 1;}

    // RGA resize (optional, CPU fallback if fails)
    RgaResizer rga_r;
    if(rga_r.load()) printf("RGA resize OK\n"); else printf("RGA not available, CPU letterbox\n");

    // NPU
    rknn_context ctx=0;rknn_init(&ctx,(void*)argv[1],0,0,nullptr);
    rknn_set_core_mask(ctx,RKNN_NPU_CORE_0);
    rknn_input_output_num io;rknn_query(ctx,RKNN_QUERY_IN_OUT_NUM,&io,sizeof(io));
    printf("NPU: in=%d out=%d\n",io.n_input,io.n_output);
    vector<rknn_tensor_attr> oa(io.n_output);
    for(int i=0;i<io.n_output;i++){oa[i].index=i;rknn_query(ctx,RKNN_QUERY_OUTPUT_ATTR,&oa[i],sizeof(oa[i]));}
    unsigned char* blob=new unsigned char[MODEL_W*MODEL_H*3];memset(blob,128,MODEL_W*MODEL_H*3);
    rknn_input in[1];memset(in,0,sizeof(in));
    in[0].index=0;in[0].type=RKNN_TENSOR_UINT8;in[0].fmt=RKNN_TENSOR_NHWC;in[0].size=MODEL_W*MODEL_H*3;in[0].buf=blob;
    rknn_inputs_set(ctx,1,in);
    rknn_output ots[io.n_output];memset(ots,0,sizeof(ots));for(int i=0;i<io.n_output;i++){ots[i].want_float=1;ots[i].index=i;}
    for(int i=0;i<WARMUP;i++){rknn_run(ctx,nullptr);rknn_outputs_get(ctx,io.n_output,ots,nullptr);rknn_outputs_release(ctx,io.n_output,ots);}
    printf("NPU ready\n");

    // MJPEG Server
    MjpegServer mjpeg; mjpeg.start(port);
    thread accept_t([&](){ mjpeg.accept_clients(); });
    mjpeg.start_send_thread();

    // 工作缓冲
    unsigned char* rgb = new unsigned char[cam.w*cam.h*3];
    unsigned char* disp= new unsigned char[cam.w*cam.h*3];

    atomic<int> nframes{0}, npersons{0};
    auto t_start = chrono::steady_clock::now();

    printf("MJPEG stream ready. Open http://<board_ip>:%d/ in browser\n", port);

    while(true) {
        auto t_loop = chrono::steady_clock::now();

        // 采集
        unsigned char* yuyv = cam.grab();
        if(!yuyv) break;

        // YUYV→RGB (CPU) + RGA resize/letterbox (硬件, 回退CPU)
        yuyv_to_rgb(yuyv, rgb, cam.w, cam.h);
        float ratio = min((float)MODEL_W/cam.w, (float)MODEL_H/cam.h);
        int nw=(int)(cam.w*ratio), nh=(int)(cam.h*ratio);
        int dw=(MODEL_W-nw)/2, dh=(MODEL_H-nh)/2;
        memset(blob,114,MODEL_W*MODEL_H*3);
        if(!rga_r.resize(rgb,cam.w,cam.h,blob,dw,dh,nw,nh)){
            // CPU letterbox
            for(int y=0;y<nh;y++){int sy=(int)(y/ratio);
                for(int x=0;x<nw;x++){int sx=(int)(x/ratio);
                    unsigned char*d=blob+((dh+y)*MODEL_W+dw+x)*3, *s=rgb+(sy*cam.w+sx)*3;
                    d[0]=s[0];d[1]=s[1];d[2]=s[2];}}
        }

        // 每帧重设输入(blob内容变了)
        rknn_inputs_set(ctx,1,in);
        // 推理
        rknn_run(ctx,nullptr);
        rknn_outputs_get(ctx,io.n_output,ots,nullptr);
        bool need_sig=(oa[0].type!=2);


        auto dets=postprocess(ots,oa.data(),need_sig,ratio,dw,dh);
        rknn_outputs_release(ctx,io.n_output,ots);

        // 画框 + 标签 + 中心坐标
        memcpy(disp, rgb, cam.w*cam.h*3);
        // 画面中心十字
        int fcx=cam.w/2, fcy=cam.h/2;
        for(int x=fcx-10;x<=fcx+10;x++){int o=fcy*cam.w+x;disp[o*3]=255;disp[o*3+1]=255;disp[o*3+2]=255;}
        for(int y=fcy-10;y<=fcy+10;y++){int o=y*cam.w+fcx;disp[o*3]=255;disp[o*3+1]=255;disp[o*3+2]=255;}

        int pc=0;
        for(auto& d:dets){
            if(d.cls!=0)continue;pc++;
            int x1=max(0,(int)d.x1), y1=max(0,(int)d.y1), x2=min(cam.w-1,(int)d.x2), y2=min(cam.h-1,(int)d.y2);
            // 绿框
            for(int x=x1;x<=x2;x++){if(y1>=0&&y1<cam.h){int o=(y1*cam.w+x)*3;disp[o]=0;disp[o+1]=255;disp[o+2]=0;}if(y2>=0&&y2<cam.h){int o=(y2*cam.w+x)*3;disp[o]=0;disp[o+1]=255;disp[o+2]=0;}}
            for(int y=y1;y<=y2;y++){if(x1>=0&&x1<cam.w){int o=(y*cam.w+x1)*3;disp[o]=0;disp[o+1]=255;disp[o+2]=0;}if(x2>=0&&x2<cam.w){int o=(y*cam.w+x2)*3;disp[o]=0;disp[o+1]=255;disp[o+2]=0;}}
            // 标签: "person 0.94"
            char lbl[32]; snprintf(lbl,sizeof(lbl),"person %.2f",d.score);
            draw_str(disp,cam.w,cam.h,x1,y1-10,lbl,0,255,0);
            // 中心偏移(画面中心为原点)
            int dx=(int)((d.x1+d.x2)*.5f)-fcx, dy=(int)((d.y1+d.y2)*.5f)-fcy;
            char xy[32]; snprintf(xy,sizeof(xy),"%+d,%+d",dx,dy);
            int tcx=(int)((d.x1+d.x2)*.5f), tcy=(int)((d.y1+d.y2)*.5f);
            // 中心红点
            for(int yy=tcy-2;yy<=tcy+2;yy++)for(int xx=tcx-2;xx<=tcx+2;xx++){int o=yy*cam.w+xx;disp[o*3]=0;disp[o*3+1]=0;disp[o*3+2]=255;}
            draw_str(disp,cam.w,cam.h,tcx+5,tcy-4,xy,255,0,0);
        }
        if(pc>0) npersons++;
        if(nframes%15==0){
            printf("  frame#%d: %d dets", (int)nframes, (int)dets.size());
            for(auto& d:dets){
                if(d.cls!=0)continue;
                printf(" [person %.2f @(%.0f,%.0f) %.0fx%.0f]",
                       d.score, (d.x1+d.x2)*.5f, (d.y1+d.y2)*.5f, d.x2-d.x1, d.y2-d.y1);
            }
            printf("\n");
        }
        // FPS文字
        char buf[32]; float fpsv = nframes*1000.0f/chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-t_start).count();
        snprintf(buf,sizeof(buf),"FPS:%.0f",fpsv);
        draw_str(disp,cam.w,cam.h,8,8,buf,255,255,255);

        // 更新显示缓冲(send线程负责编码+发送)
        {
            lock_guard<mutex> lk(mjpeg.disp_mtx);
            mjpeg.disp_buf.assign(disp, disp + cam.w*cam.h*3);
            mjpeg.disp_w = cam.w; mjpeg.disp_h = cam.h;
        }
        mjpeg.has_disp = true;

        // FPS统计
        int n = ++nframes;
        if(n%30==0){
            auto ms=chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-t_start).count();
            printf("  FPS:%.1f  persons:%d  latency:%.0fms\n", n*1000.0/ms, (int)npersons,
                   chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now()-t_loop).count()/1000.0);
        }

        delete[] yuyv;
    }

    mjpeg.quit_send = true; usleep(50000);
    delete[] rgb; delete[] disp; delete[] blob; rknn_destroy(ctx);
    printf("Done. %d frames\n",(int)nframes);
    return 0;
}
