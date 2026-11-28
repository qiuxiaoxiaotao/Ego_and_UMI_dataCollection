#include "../native/board_bridge.hpp"

int main(int argc, char** argv) {
    if(argc!=2) return 2;
    umi_board::Bridge bridge(argv[1]);
    cv::Mat image(1024,1280,CV_8UC3,cv::Scalar(40,120,200));
    for(int i=0;i<1000;++i) {
        bridge.image(100.+i/30.,image);
        std::this_thread::sleep_for(std::chrono::milliseconds(33));
    }
}
