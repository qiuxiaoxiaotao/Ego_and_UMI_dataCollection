#pragma once
// Optional, lossless recording bridge. One worker owns its PAIR socket;
// neither camera acquisition nor SLAM ever waits for disk or network I/O.
#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <sstream>
#include <iomanip>
#include <thread>
#include <ctime>
#include <cmath>
#include <iostream>
#include <opencv2/core.hpp>
#include <zmq.h>

namespace umi_capture {
inline unsigned long long monotonic_ns() {
    timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<unsigned long long>(t.tv_sec)*1000000000ULL+t.tv_nsec;
}
struct Item { std::string header; cv::Mat left, right; };
struct Frame { unsigned long long seq, host; std::string capture; };

class Bridge {
    std::mutex mutex_;
    std::deque<Item> queue_;
    std::map<double, Frame> frames_;
    std::atomic<bool> quit_{false};
    bool active_ = false;
    std::string capture_, error_;
    unsigned long long seq_ = 0, image_count_ = 0;
    size_t queued_images_ = 0;
    std::thread thread_;
    std::string endpoint_;
    double fps_;

    void enqueue(Item item) {
        if (queue_.size() >= 256 || (!item.left.empty() && queued_images_ >= 4)) {
            if (active_ || !item.left.empty()) {
                error_ = "capture_queue_overflow"; active_ = false;
            }
            return;
        }
        if (!item.left.empty()) ++queued_images_;
        queue_.push_back(std::move(item));
    }
    bool send(void* socket, const Item& item) {
        bool rgb = !item.left.empty();
        if (zmq_send(socket, item.header.data(), item.header.size(), rgb ? ZMQ_SNDMORE : 0) < 0) return false;
        if (!rgb) return true;
        if (zmq_send(socket, item.left.data, item.left.total()*3, ZMQ_SNDMORE) < 0) return false;
        return zmq_send(socket, item.right.data, item.right.total()*3, 0) >= 0;
    }
    void run() {
        void* context = zmq_ctx_new();
        void* socket = zmq_socket(context, ZMQ_PAIR);
        int linger=0, hwm=8, timeout=20;
        zmq_setsockopt(socket, ZMQ_LINGER, &linger, sizeof(linger));
        zmq_setsockopt(socket, ZMQ_SNDHWM, &hwm, sizeof(hwm));
        zmq_setsockopt(socket, ZMQ_SNDTIMEO, &timeout, sizeof(timeout));
        if (zmq_bind(socket, endpoint_.c_str()) != 0) {
            std::cerr << "[capture] bind failed: " << endpoint_ << ": " << zmq_strerror(zmq_errno()) << std::endl;
            zmq_close(socket); zmq_ctx_term(context); return;
        }
        auto heartbeat = monotonic_ns();
        while (!quit_) {
            char command[256];
            int n = zmq_recv(socket, command, sizeof(command)-1, ZMQ_DONTWAIT);
            if (n > 0 && n < static_cast<int>(sizeof(command))) {
                command[n] = 0;
                std::istringstream in(command); std::string verb, id; in >> verb >> id;
                std::lock_guard<std::mutex> lock(mutex_);
                if (verb == "START" && !active_ && id.size() == 32 && id.find_first_not_of("0123456789abcdef") == std::string::npos) {
                    capture_ = id; error_.clear(); image_count_ = 0; active_ = true;
                    enqueue({"{\"version\":1,\"kind\":\"started\",\"capture\":\""+id+"\"}", {}, {}});
                } else if (verb == "STOP" && id == capture_) {
                    active_ = false;
                    enqueue({"{\"version\":1,\"kind\":\"stopped\",\"capture\":\""+id+
                        "\",\"images\":"+std::to_string(image_count_)+"}", {}, {}});
                } else if (verb == "RESET" && !active_) {
                    error_.clear();
                    enqueue({"{\"version\":1,\"kind\":\"reset\"}", {}, {}});
                }
            }
            Item item;
            bool have=false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!queue_.empty()) {
                    item=std::move(queue_.front()); queue_.pop_front(); have=true;
                    if (!item.left.empty()) --queued_images_;
                }
            }
            if (have && !send(socket, item)) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (active_ || !item.left.empty()) { error_="capture_send_timeout"; active_=false; }
            }
            if (monotonic_ns()-heartbeat > 250000000ULL) {
                std::string error;
                { std::lock_guard<std::mutex> lock(mutex_); error=error_; }
                send(socket, {"{\"version\":1,\"kind\":\"hello\",\"target_fps\":"+
                    std::to_string(fps_)+",\"error\":\""+error+"\"}", {}, {}});
                heartbeat=monotonic_ns();
            }
            if (!have) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        zmq_close(socket); zmq_ctx_term(context);
    }
public:
    Bridge(std::string endpoint, double fps): endpoint_(std::move(endpoint)), fps_(fps) {
        thread_=std::thread(&Bridge::run, this);
    }
    ~Bridge() { quit_=true; if(thread_.joinable()) thread_.join(); }
    void image(double time, unsigned long long host, const cv::Mat& left, const cv::Mat& right) {
        std::lock_guard<std::mutex> lock(mutex_);
        Frame frame{++seq_, host, active_ ? capture_ : ""};
        frames_[time]=frame;
        while (frames_.size()>512) frames_.erase(frames_.begin());
        std::ostringstream s; s << std::setprecision(17);
        s << "{\"version\":1,\"kind\":\"image\",\"seq\":" << frame.seq
          << ",\"device_time\":" << time << ",\"host_ns\":" << host
          << ",\"width\":" << left.cols << ",\"height\":" << left.rows
          << ",\"color\":\"BGR8\",\"capture\":\"" << frame.capture << "\"}";
        if (active_) {
            if (left.type()!=CV_8UC3 || right.type()!=CV_8UC3 || left.size()!=right.size()) {
                error_="capture_requires_stereo_BGR8"; active_=false; return;
            }
            enqueue({s.str(), left.clone(), right.clone()});
            ++image_count_;
        } else enqueue({s.str(), {}, {}});
    }
    void pose(double time, bool valid, unsigned long long epoch, const double* xyz_xyzw) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto f=frames_.find(time);
        if (f==frames_.end()) return;
        const auto frame=f->second;
        std::ostringstream s; s << std::setprecision(17);
        s << "{\"version\":1,\"kind\":\"pose\",\"seq\":" << frame.seq
          << ",\"device_time\":" << time << ",\"host_ns\":" << frame.host
          << ",\"epoch\":" << epoch << ",\"valid\":" << (valid ? "true" : "false")
          << ",\"convention\":\"T_cw\",\"pose\":[";
        for (int i=0;i<7;++i) { if(i) s << ','; s << (std::isfinite(xyz_xyzw[i]) ? xyz_xyzw[i] : 0.0); }
        s << "]}";
        enqueue({s.str(), {}, {}});
        frames_.erase(f);
    }
};
} // namespace umi_capture
