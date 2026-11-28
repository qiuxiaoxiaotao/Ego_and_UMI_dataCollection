// Exercises only X11/Pangolin window ownership. No camera, SLAM or test images.
#include "EmbeddedViewerWindow.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>

int main(int argc, char **argv) {
    if(argc != 3) return 2;
    try {
        const Window expectedParent = std::stoul(argv[1]);
        const std::string stopFile = argv[2];
        {
            ORB_SLAM3::EmbeddedViewerWindow window("Native embedding test", expectedParent);
            auto *x = dynamic_cast<pangolin::X11Window*>(pangolin::GetBoundWindow());
            auto *display = x->display->display;
            unsigned int frame = 0;
            while(!std::ifstream(stopFile).good()) {
                // Reproduce a delayed WM reparent after initialization. The
                // next render iteration must restore the child, not leave it
                // on the desktop alongside a permanently empty Tk container.
                if(frame == 30) {
                    XReparentWindow(display, x->win, DefaultRootWindow(display), 0, 0);
                    XSync(display, False);
                }
                // A late ConfigureNotify can still describe the original
                // standalone window after the native child is correctly sized.
                if(frame == 60) pangolin::process::Resize(1000, 400);
                window.Resize();
                Window root, parent, *children = nullptr;
                unsigned int count = 0;
                const bool queried = XQueryTree(display, x->win, &root, &parent, &children, &count);
                if(children) XFree(children);
                if(!queried || parent != expectedParent)
                    throw std::runtime_error("Native preview detached from its Tk row");
                XWindowAttributes child, host;
                XGetWindowAttributes(display, x->win, &child);
                XGetWindowAttributes(display, expectedParent, &host);
                if(!child.override_redirect)
                    throw std::runtime_error("Embedded preview is still managed as a top-level window");
                // The host may resize between queries. Allow an iteration for
                // geometry changes; verify settled dimensions below as well.
                if(frame == 100 && (child.width != host.width || child.height != host.height))
                    throw std::runtime_error("Native preview did not follow host resize");
                const auto &viewport = pangolin::DisplayBase().v;
                if(frame == 60 && (viewport.w != host.width || viewport.h != host.height))
                    throw std::runtime_error("Pangolin viewport kept stale standalone dimensions");
                glClearColor(.08f, .08f, .08f, 1.f);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                pangolin::FinishFrame();
                if(frame == 10) std::ofstream(stopFile + ".ready") << "ready\n";
                if(frame == 110) std::ofstream(stopFile + ".checked") << "checked\n";
                ++frame;
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
        }
        std::ofstream(stopFile + ".closed") << "closed\n";
    } catch(const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
