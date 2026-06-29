from pathlib import Path


DUAL_CPP = Path("/root/catkin_ws/src/lidar_add_rgb/src/lidar_add_rgb_dual.cpp")
CALIB = Path("/root/catkin_ws/src/FAST-LIVO2/config/edu_sensor_calib.yaml")
DUAL_CFG = Path("/root/catkin_ws/src/lidar_add_rgb/config/dual_cam_edu.yaml")


def replace_once(text, old, new, label):
    if old not in text:
        raise SystemExit(f"Target block not found: {label}")
    return text.replace(old, new, 1)


cpp = DUAL_CPP.read_text()

if "#include <fstream>" not in cpp:
    cpp = cpp.replace(
        "#include <opencv2/calib3d.hpp>\n",
        "#include <opencv2/calib3d.hpp>\n#include <fstream>\n#include <cstdint>\n#include <cstdio>\n#include <csignal>\n",
    )

helper = r'''
static bool getFileSizeBytes(const std::string &path, std::uintmax_t &size)
{
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return false;
  size = static_cast<std::uintmax_t>(in.tellg());
  return true;
}

static bool ensureParentDir(const std::string &path)
{
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos || slash == 0) return true;
  const std::string dir = path.substr(0, slash);
  return system(("mkdir -p '" + dir + "'").c_str()) == 0;
}

static bool writeStrictBinaryPcd(const std::string &path, const pcl::PointCloud<pcl::PointXYZRGB> &cloud)
{
  if (!ensureParentDir(path)) {
    ROS_ERROR("strict_pcd: failed to create parent directory for %s", path.c_str());
    return false;
  }
  const std::string tmp = path + ".tmp";
  const std::size_t point_count = cloud.size();
  const std::uintmax_t point_step = 16;

  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out) {
    ROS_ERROR("strict_pcd: cannot open %s", tmp.c_str());
    return false;
  }

  out << "# .PCD v0.7 - Point Cloud Data file format\n"
      << "VERSION 0.7\n"
      << "FIELDS x y z rgb\n"
      << "SIZE 4 4 4 4\n"
      << "TYPE F F F U\n"
      << "COUNT 1 1 1 1\n"
      << "WIDTH " << point_count << "\n"
      << "HEIGHT 1\n"
      << "VIEWPOINT 0 0 0 1 0 0 0\n"
      << "POINTS " << point_count << "\n"
      << "DATA binary\n";
  const std::uintmax_t header_bytes = static_cast<std::uintmax_t>(out.tellp());

  for (const auto &pt : cloud.points) {
    const std::uint32_t rgb = (static_cast<std::uint32_t>(pt.r) << 16) |
                              (static_cast<std::uint32_t>(pt.g) << 8) |
                              static_cast<std::uint32_t>(pt.b);
    out.write(reinterpret_cast<const char*>(&pt.x), sizeof(float));
    out.write(reinterpret_cast<const char*>(&pt.y), sizeof(float));
    out.write(reinterpret_cast<const char*>(&pt.z), sizeof(float));
    out.write(reinterpret_cast<const char*>(&rgb), sizeof(std::uint32_t));
  }
  out.close();

  std::uintmax_t actual_size = 0;
  const std::uintmax_t expected_size = header_bytes + point_count * point_step;
  if (!getFileSizeBytes(tmp, actual_size) || actual_size != expected_size) {
    ROS_ERROR("strict_pcd: size check failed for %s expected=%ju actual=%ju", tmp.c_str(), expected_size, actual_size);
    std::remove(tmp.c_str());
    return false;
  }
  std::remove(path.c_str());
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    ROS_ERROR("strict_pcd: rename failed %s -> %s", tmp.c_str(), path.c_str());
    std::remove(tmp.c_str());
    return false;
  }
  ROS_INFO("strict_pcd: wrote %zu points to %s", point_count, path.c_str());
  return true;
}

static bool writeStrictBinaryPly(const std::string &path, const pcl::PointCloud<pcl::PointXYZRGB> &cloud)
{
  if (!ensureParentDir(path)) {
    ROS_ERROR("strict_ply: failed to create parent directory for %s", path.c_str());
    return false;
  }
  const std::string tmp = path + ".tmp";
  const std::size_t point_count = cloud.size();
  const std::uintmax_t point_step = 15;

  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out) {
    ROS_ERROR("strict_ply: cannot open %s", tmp.c_str());
    return false;
  }

  out << "ply\n"
      << "format binary_little_endian 1.0\n"
      << "element vertex " << point_count << "\n"
      << "property float x\n"
      << "property float y\n"
      << "property float z\n"
      << "property uchar red\n"
      << "property uchar green\n"
      << "property uchar blue\n"
      << "end_header\n";
  const std::uintmax_t header_bytes = static_cast<std::uintmax_t>(out.tellp());

  for (const auto &pt : cloud.points) {
    out.write(reinterpret_cast<const char*>(&pt.x), sizeof(float));
    out.write(reinterpret_cast<const char*>(&pt.y), sizeof(float));
    out.write(reinterpret_cast<const char*>(&pt.z), sizeof(float));
    out.write(reinterpret_cast<const char*>(&pt.r), sizeof(std::uint8_t));
    out.write(reinterpret_cast<const char*>(&pt.g), sizeof(std::uint8_t));
    out.write(reinterpret_cast<const char*>(&pt.b), sizeof(std::uint8_t));
  }
  out.close();

  std::uintmax_t actual_size = 0;
  const std::uintmax_t expected_size = header_bytes + point_count * point_step;
  if (!getFileSizeBytes(tmp, actual_size) || actual_size != expected_size) {
    ROS_ERROR("strict_ply: size check failed for %s expected=%ju actual=%ju", tmp.c_str(), expected_size, actual_size);
    std::remove(tmp.c_str());
    return false;
  }
  std::remove(path.c_str());
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    ROS_ERROR("strict_ply: rename failed %s -> %s", tmp.c_str(), path.c_str());
    std::remove(tmp.c_str());
    return false;
  }
  ROS_INFO("strict_ply: wrote %zu points to %s", point_count, path.c_str());
  return true;
}

static void handleSigtermForDualRgb(int) { ros::requestShutdown(); }
'''

if "writeStrictBinaryPcd" not in cpp:
    cpp = cpp.replace("using PointType = pcl::PointXYZI;\n", "using PointType = pcl::PointXYZI;\n" + helper + "\n")

cpp = replace_once(
    cpp,
    '''    pnh_.param<int>("point_stride", point_stride_, 1);
    pnh_.param<bool>("assume_cloud_in_world_frame", cloud_in_world_, false);
''',
    '''    pnh_.param<int>("point_stride", point_stride_, 1);
    pnh_.param<bool>("assume_cloud_in_world_frame", cloud_in_world_, false);
    std::string calibration_source;
    pnh_.param<std::string>("calibration_source", calibration_source, "unknown");
    ROS_INFO("MetaCam FAST-LIVO calibration source: %s", calibration_source.c_str());
''',
    "calibration source log",
)

cpp = replace_once(
    cpp,
    '''    std::lock_guard<std::mutex> ag(accum_mtx_);
    if (pcl::io::savePCDFileBinary(resolved_dual_rgb_pcd_path_, *map_accum_) == 0)
      ROS_INFO("save_dual_rgb_pcd: wrote %zu points to %s", map_accum_->size(), resolved_dual_rgb_pcd_path_.c_str());
    else
      ROS_ERROR("save_dual_rgb_pcd: failed to write %s", resolved_dual_rgb_pcd_path_.c_str());
''',
    '''    std::lock_guard<std::mutex> ag(accum_mtx_);
    std::string ply_path = resolved_dual_rgb_pcd_path_;
    const size_t dot = ply_path.find_last_of('.');
    if (dot == std::string::npos) ply_path += ".ply";
    else ply_path = ply_path.substr(0, dot) + ".ply";

    const bool pcd_ok = writeStrictBinaryPcd(resolved_dual_rgb_pcd_path_, *map_accum_);
    const bool ply_ok = writeStrictBinaryPly(ply_path, *map_accum_);
    if (pcd_ok && ply_ok)
      ROS_INFO("save_dual_rgb_pcd: strict binary PCD/PLY saved, point count=%zu", map_accum_->size());
''',
    "dual strict save",
)

cpp = replace_once(
    cpp,
    '''int main(int argc, char **argv)
{
  ros::init(argc, argv, "lidar_add_rgb_dual");
''',
    '''int main(int argc, char **argv)
{
  signal(SIGTERM, handleSigtermForDualRgb);
  ros::init(argc, argv, "lidar_add_rgb_dual");
''',
    "dual SIGTERM handler",
)

DUAL_CPP.write_text(cpp)


CALIB.write_text(
    """# Generated from /home/baobaozi/metacam/metacam_data/测绘302/info/calibration.json
calibration_source: "metacam_data/测绘302/info/calibration.json"

extrin_calib:
  extrinsic_T: [0.011, 0.02329, -0.04412]
  extrinsic_R: [1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0]
  Rcl: [0.8495656076401703, -0.4296977318221674, 0.3059381489104752,
        0.3399051849970274, 0.002444056553171814, -0.9404565808713129,
        0.4033642980037029, 0.9029695313569049, 0.14813286025261707]
  Pcl: [0.03555416870379256, -0.07422111191405201, -0.0274225205922639]

img_resize_ratio: 0.5

cam_model: EquidistantCamera
cam_width: 2912
cam_height: 2912
scale: 1.0
cam_fx: 788.3482301824239
cam_fy: 788.6026665521899
cam_cx: 1447.370027292073
cam_cy: 1452.9467050814167
k1: 0.08333266012017947
k2: -0.013303631506791288
k3: -0.0024319428956782983
k4: -0.00016937515174739155

cam0:
  rostopic: "/camera/left/jpeg"
  compressed: true
  camera_model: "fisheye"
  intrinsics: [788.3482301824239, 788.6026665521899, 1447.370027292073, 1452.9467050814167]
  distortion_coeffs: [0.08333266012017947, -0.013303631506791288, -0.0024319428956782983, -0.00016937515174739155]
  resolution: [2912, 2912]
  T_lidar_cam: [0.8495656076401703, -0.4296977318221674, 0.3059381489104752, 0.03555416870379256,
                0.3399051849970274, 0.002444056553171814, -0.9404565808713129, -0.07422111191405201,
                0.4033642980037029, 0.9029695313569049, 0.14813286025261707, -0.0274225205922639,
                0.0, 0.0, 0.0, 1.0]

cam1:
  rostopic: "/camera/right/jpeg"
  compressed: true
  camera_model: "fisheye"
  intrinsics: [789.6866166229506, 789.9421650323131, 1449.1495999068507, 1449.3585215359014]
  distortion_coeffs: [0.08226053608105237, -0.011437150514890545, -0.004097168670749255, 0.00027388399121337824]
  resolution: [2912, 2912]
  T_lidar_cam: [-0.8444515279231115, -0.4349290019771651, -0.31262983794028454, -0.020967288183459155,
                0.34751306206291543, -0.0007193340420554861, -0.9376745868760825, -0.07441553522257377,
                0.4075970117985137, -0.9004641705346876, 0.15175147418788193, -0.030354919504715826,
                0.0, 0.0, 0.0, 1.0]

lidar0:
  T_lidar_imu: [1.0, 0.0, 0.0, 0.011,
                0.0, 1.0, 0.0, 0.02329,
                0.0, 0.0, 1.0, -0.04412,
                0.0, 0.0, 0.0, 1.0]
"""
)

cfg = DUAL_CFG.read_text()
cfg = cfg.replace('dual_rgb_pcd_filename: "all_raw_points_dual_rgb.pcd"', 'dual_rgb_pcd_filename: "lidar.pcd"')
cfg = cfg.replace('dual_rgb_bag_filename: "camera.bag"', 'dual_rgb_bag_filename: "camera.bag"')
DUAL_CFG.write_text(cfg)

print("Applied MetaCam FAST-LIVO edu2 patch")
