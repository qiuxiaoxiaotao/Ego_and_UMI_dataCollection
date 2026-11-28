#include "Map.h"
#include "FrameDrawer.h"
#include <cassert>

static Sophus::SE3f corrected(const Sophus::SE3f& pose, const Sophus::SE3f& correction, float scale) {
    return Sophus::SE3f(correction.rotationMatrix() * pose.rotationMatrix(),
                        scale * correction.rotationMatrix() * pose.translation() + correction.translation());
}

static void stable_publication() {
    ORB_SLAM3::Map map(0);
    ORB_SLAM3::KeyFrame origin;
    origin.mnId = 0;
    origin.UpdateMap(&map);
    const Sophus::SE3f reference(Sophus::SO3f::exp(Eigen::Vector3f(.1f,.2f,-.1f)), Eigen::Vector3f(1,2,3));
    origin.SetPose(reference.inverse());
    origin.SetVelocity(Eigen::Vector3f::Zero());
    map.AddKeyFrame(&origin);
    const Sophus::SE3f camera(Sophus::SO3f::exp(Eigen::Vector3f(.2f,-.1f,.3f)), Eigen::Vector3f(2,4,1));
    Sophus::SE3f published;
    std::pair<unsigned long,unsigned long> identity, next;
    assert(map.GetStablePublicationPose(camera.inverse(),published,identity));
    assert((published.matrix()-camera.inverse().matrix()).norm()<1e-5f);

    // IMU gravity/scale refinement: move the entire internal map, not the output.
    const Sophus::SE3f change(Sophus::SO3f::exp(Eigen::Vector3f(.3f,-.4f,.2f)),Eigen::Vector3f(3,-2,1));
    map.ApplyScaledRotation(change,1.12f,true);
    auto internal = corrected(camera,change,1.12f);
    assert(map.GetStablePublicationPose(internal.inverse(),published,next));
    assert(identity==next);
    assert((published.matrix()-camera.inverse().matrix()).norm()<1e-5f);

    // Actual motion must survive the compensation (no previous-pose pinning).
    const Sophus::SE3f moved(Sophus::SO3f::exp(Eigen::Vector3f(.4f,.1f,.2f)),camera.translation()+Eigen::Vector3f(.3f,0,.1f));
    internal = corrected(moved,change,1.12f);
    assert(map.GetStablePublicationPose(internal.inverse(),published,next));
    assert((published.matrix()-moved.inverse().matrix()).norm()<1e-5f);

    // A second correction composes, including the cumulative scale.
    const Sophus::SE3f change2(Sophus::SO3f::exp(Eigen::Vector3f(-.2f,.1f,.5f)),Eigen::Vector3f(-1,3,2));
    map.ApplyScaledRotation(change2,.93f,true);
    internal = corrected(internal,change2,.93f);
    assert(map.GetStablePublicationPose(internal.inverse(),published,next));
    assert(next==identity);
    assert((published.matrix()-moved.inverse().matrix()).norm()<2e-5f);

    // Loop/global BA may revise the fixed keyframe as well. Stay in its original
    // gauge without deleting alignment; non-rigid map corrections remain real.
    origin.SetPose((change*origin.GetPoseInverse()).inverse());
    internal = change*internal;
    map.InformNewBigChange();
    assert(map.GetStablePublicationPose(internal.inverse(),published,next));
    assert(next==identity);
    assert((published.matrix()-moved.inverse().matrix()).norm()<3e-5f);

    map.clear();
    // A rebuild is observable before the new map has any valid pose/keyframe.
    next = map.GetPublicationIdentity();
    assert(next.first==identity.first && next.second>identity.second);
    assert(!map.GetStablePublicationPose(internal.inverse(),published,next));
    origin.UpdateMap(&map);
    origin.SetPose(reference.inverse());
    map.AddKeyFrame(&origin);
    assert(map.GetStablePublicationPose(camera.inverse(),published,next));
    assert(next.first==identity.first && next.second>identity.second);
    assert((published.matrix()-camera.inverse().matrix()).norm()<1e-5f);
    identity=next;
    map.ChangeId(999);
    assert(map.GetStablePublicationPose(camera.inverse(),published,next));
    assert(next.first!=identity.first);
}

int main() {
    stable_publication();
    ORB_SLAM3::Map map(0);
    auto a=map.GetWorldReference();
    map.IncreaseChangeIndex();
    assert(map.GetWorldReference()==a); // ordinary optimization is not a reset
    map.ApplyScaledRotation(Sophus::SE3f(),1.f);
    auto b=map.GetWorldReference();
    assert(b.first==a.first && b.second>a.second);
    map.InformNewBigChange();
    assert(map.GetWorldReference().second>b.second);
    b=map.GetWorldReference(); map.clear();
    assert(map.GetWorldReference().second>b.second);
    map.ChangeId(999); assert(map.GetWorldReference().first==999);

    // No tracking/IMU input, camera window, or graphics context is needed for
    // the initialization fallback to return an actual acquired RGB frame.
    ORB_SLAM3::FrameDrawer drawer(nullptr);
    drawer.EnableColorPreview(true);
    cv::Mat raw(1024,1280,CV_8UC3,cv::Scalar(40,120,200));
    drawer.SetPreviewImage(raw,123.456);
    cv::Mat displayed=drawer.DrawFrame();
    assert(displayed.size()==raw.size());
    assert(displayed.at<cv::Vec3b>(500,500)==raw.at<cv::Vec3b>(500,500));
    assert(drawer.GetDrawnTimestamp()==123.456);
    drawer.EnableColorPreview(false);
}
