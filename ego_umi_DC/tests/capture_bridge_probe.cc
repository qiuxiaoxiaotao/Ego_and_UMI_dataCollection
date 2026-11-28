// Offline transport fixture. Does not link SLAM, access cameras, or open a GUI.
#include "../native/capture_bridge.hpp"
int main(int argc, char** argv) {
    if(argc!=2) return 2;
    umi_capture::Bridge bridge(argv[1], 15);
    cv::Mat l(48,64,CV_8UC3), r(48,64,CV_8UC3);
    for(int i=0;i<300;++i) {
        l.setTo(cv::Scalar(i%200,40,160)); r.setTo(cv::Scalar(190,50,i%200));
        double timestamp=1000.+i/15.;
        bridge.image(timestamp, umi_capture::monotonic_ns(), l, r);
        const double pose[7]={-.001*i,0,0,0,0,0,1};
        bridge.pose(timestamp, true, 123456, pose);
        std::this_thread::sleep_for(std::chrono::milliseconds(67));
    }
}
