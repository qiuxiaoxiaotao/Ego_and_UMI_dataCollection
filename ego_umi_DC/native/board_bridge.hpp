// Bounded, on-demand reference-eye snapshots; independent of the recording PAIR.
#pragma once
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <zmq.h>

namespace umi_board {
class Bridge {
    std::atomic<bool> quit_{false};
    std::atomic<long long> requested_{0};
    std::mutex mutex_;
    cv::Mat image_;
    double stamp_=0;
    long long copied_=0;
    std::string endpoint_;
    std::thread thread_;
    static long long now() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void run() {
        void* ctx=zmq_ctx_new();
        auto openSocket = [&]() {
        void* socket=zmq_socket(ctx,ZMQ_REP);
        int timeout=100,linger=0,hwm=2;
        zmq_setsockopt(socket,ZMQ_RCVTIMEO,&timeout,sizeof(timeout));
        zmq_setsockopt(socket,ZMQ_SNDTIMEO,&timeout,sizeof(timeout));
        zmq_setsockopt(socket,ZMQ_LINGER,&linger,sizeof(linger));
        zmq_setsockopt(socket,ZMQ_SNDHWM,&hwm,sizeof(hwm));
        if(zmq_bind(socket,endpoint_.c_str())!=0) {
            std::cerr << "[board] bind failed: " << endpoint_ << std::endl;
            zmq_close(socket); return static_cast<void*>(nullptr);
        }
        return socket;
        };
        void* socket=openSocket();
        if(!socket) { zmq_ctx_term(ctx); return; }
        while(!quit_) {
            char command[16]; int n=zmq_recv(socket,command,sizeof(command),0);
            if(n<0) continue;
            const bool request=n==5 && std::string(command,5)=="FRAME";
            if(request) requested_=now();
            cv::Mat image; double stamp=0;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if(request && now()-copied_<500) { image=image_; stamp=stamp_; }
            }
            std::vector<unsigned char> encoded;
            try {
                if(!image.empty()) cv::imencode(".jpg",image,encoded,{cv::IMWRITE_JPEG_QUALITY,95});
            } catch(const cv::Exception& e) { std::cerr << "[board] " << e.what() << std::endl; }
            std::ostringstream h; h << std::setprecision(17);
            if(encoded.empty()) h << "{\"kind\":\"waiting\"}";
            else h << "{\"kind\":\"board_image\",\"device_time\":" << stamp
                   << ",\"width\":" << image.cols << ",\"height\":" << image.rows << "}";
            const auto header=h.str();
            int sent=zmq_send(socket,header.data(),header.size(),encoded.empty()?0:ZMQ_SNDMORE);
            if(sent>=0 && !encoded.empty()) sent=zmq_send(socket,encoded.data(),encoded.size(),0);
            if(sent<0) {
                // Restore the REP state after a timed-out multipart reply.
                zmq_close(socket); socket=openSocket();
                if(!socket) break;
            }
        }
        if(socket) zmq_close(socket);
        zmq_ctx_term(ctx);
    }
public:
    explicit Bridge(std::string endpoint):endpoint_(std::move(endpoint)),thread_(&Bridge::run,this) {}
    ~Bridge() { quit_=true; if(thread_.joinable()) thread_.join(); }
    void image(double stamp,const cv::Mat& reference) {
        const auto t=now();
        if(t-requested_.load()>1000 || t-copied_<100) return;
        std::lock_guard<std::mutex> lock(mutex_);
        image_=reference.clone(); stamp_=stamp; copied_=t;
    }
};
}
