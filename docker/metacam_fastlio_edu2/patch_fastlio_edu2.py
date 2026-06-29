from pathlib import Path


CPP = Path("/root/catkin_ws/src/lidar_add_rgb/src/lidar_add_rgb.cpp")
HEADER = Path("/root/catkin_ws/src/lidar_add_rgb/include/lidar_add_rgb.h")
MAIN = Path("/root/catkin_ws/src/lidar_add_rgb/src/main.cpp")
MONO = Path("/root/catkin_ws/src/lidar_add_rgb/config/mono_custom.yaml")
MID360 = Path("/root/catkin_ws/src/FAST_LIO/config/mid360.yaml")


def replace_once(text, old, new, label):
    if old not in text:
        raise SystemExit(f"Target block not found: {label}")
    return text.replace(old, new, 1)


header = HEADER.read_text()
header = replace_once(
    header,
    "    bool initialize(ros::NodeHandle& nh);\n    void run();\n",
    "    bool initialize(ros::NodeHandle& nh);\n    void run();\n    void save_on_shutdown();\n",
    "public save_on_shutdown declaration",
)
header = replace_once(
    header,
    "    pcl::PointCloud<pcl::PointXYZRGB> all_pc_;  // 累积的彩色点云\n",
    "    pcl::PointCloud<pcl::PointXYZRGB> all_pc_;  // 累积的彩色点云\n    bool pcd_saved_ = false;\n",
    "pcd_saved_ member",
)
HEADER.write_text(header)


main = MAIN.read_text()
main = replace_once(
    main,
    "    signal(SIGINT, SigHandle);\n",
    "    signal(SIGINT, SigHandle);\n    signal(SIGTERM, SigHandle);\n",
    "SIGTERM handler",
)
main = replace_once(
    main,
    "    while (ros::ok()) {\n        ros::spinOnce();\n        lidar_add_rgb->run();\n        rate.sleep();\n    }\n    \n    ROS_INFO(\"finishing add rgb\");\n    return 0;\n",
    "    while (ros::ok() && !FLAG_EXIT) {\n        ros::spinOnce();\n        lidar_add_rgb->run();\n        rate.sleep();\n    }\n\n    ROS_INFO(\"finishing add rgb\");\n    lidar_add_rgb->save_on_shutdown();\n    ros::shutdown();\n    return 0;\n",
    "main shutdown save path",
)
MAIN.write_text(main)


cpp = CPP.read_text()
if "#include <fstream>" not in cpp:
    cpp = cpp.replace(
        "#include <boost/filesystem.hpp>\n",
        "#include <boost/filesystem.hpp>\n#include <fstream>\n#include <cstdint>\n",
    )

cpp = replace_once(
    cpp,
    """    nh.param<std::string>("project_root_path", project_root_path_, ""); 
    nh.param<std::string>("project_name", project_name_, "20250705");
    ros::param::get("/lidar_add_rgb/project_name", project_name_); 
""",
    """    nh.param<std::string>("project_root_path", project_root_path_, ""); 
    nh.param<std::string>("project_name", project_name_, "20250705");
    ros::param::get("/lidar_add_rgb/project_name", project_name_);
    std::string calibration_source;
    nh.param<std::string>("calibration_source", calibration_source, "unknown");
    ROS_INFO("MetaCam calibration source: %s", calibration_source.c_str());
""",
    "calibration source log",
)

cpp = replace_once(
    cpp,
    """bool LidarAddRGB::save_pcd_service(std_srvs::Empty::Request& req, std_srvs::Empty::Response& res) {
    ROS_INFO("Service called: saving colored point cloud...");
    
    // 使用互斥锁确保线程安全
    std::lock_guard<std::mutex> lock(save_mutex_);
    
    save_pcd();
    
    return true;
}
""",
    """bool LidarAddRGB::save_pcd_service(std_srvs::Empty::Request& req, std_srvs::Empty::Response& res) {
    ROS_INFO("Service called: saving colored point cloud...");
    save_on_shutdown();
    return true;
}

void LidarAddRGB::save_on_shutdown() {
    std::lock_guard<std::mutex> lock(save_mutex_);
    if (pcd_saved_) {
        ROS_INFO("Colored point cloud already saved, skipping duplicate save.");
        return;
    }

    save_pcd();
}
""",
    "service callback and shutdown save",
)

cpp = replace_once(
    cpp,
    """void LidarAddRGB::save_pcd() {
    if (all_pc_.empty()) {
        ROS_WARN("No point cloud data to save");
        return;
    }

    // 构建保存路径
    std::string save_path = project_root_path_ + "/" + project_name_;
    std::string save_pcd_file = save_path + "/colored_pointcloud.pcd";
    std::string save_ply_file = save_path + "/colored_pointcloud.ply";

    // 创建目录
    if (!boost::filesystem::exists(save_path)) {
        boost::filesystem::create_directories(save_path);
        ROS_INFO("Created directory: %s", save_path.c_str());
    }

    ROS_INFO("Saving %zu points to binary PCD: %s...", all_pc_.size(), save_pcd_file.c_str());

    if (-1 == pcl::io::savePCDFileBinary(save_pcd_file, all_pc_)) {
        ROS_ERROR("Failed to save binary PCD file: %s", save_pcd_file.c_str());
        return;
    }

    ROS_INFO("Saving %zu points to PLY: %s...", all_pc_.size(), save_ply_file.c_str());

    if (-1 == pcl::io::savePLYFileBinary(save_ply_file, all_pc_)) {
        ROS_ERROR("Failed to save PLY file: %s", save_ply_file.c_str());
        return;
    }

    ROS_INFO("Colored point cloud saved.");
    ROS_INFO("Binary PCD: %s", save_pcd_file.c_str());
    ROS_INFO("PLY: %s", save_ply_file.c_str());
    ROS_INFO("Total points: %zu", all_pc_.size());

    // 如果开启了评估模式，保存每一帧点云和位姿
    if (save_assessment_) {
        ROS_INFO("Saving assessment data...");
        
        // 创建评估子目录
        std::string assess_path = save_path + "/assessment";
        if (!boost::filesystem::exists(assess_path)) {
            boost::filesystem::create_directories(assess_path);
        }
        
        // 保存每一帧点云
        for (size_t j = 0; j < save_pcds_.size(); j++) {
            std::string index_ = std::to_string(j);
            std::string frame_pcd = assess_path + "/" + index_ + ".pcd";
            pcl::io::savePCDFileBinary(frame_pcd, *save_pcds_[j]);
            
            if (j % 100 == 0) {
                ROS_INFO("Saved frame %zu/%zu", j, save_pcds_.size());
            }
        }
        
        // 保存位姿
        std::string pose_file = assess_path + "/poses.txt";
        std::ofstream file_pose_optimized(pose_file, std::ios::out);
        
        if (!file_pose_optimized) {
            ROS_ERROR("Cannot open file to save poses: %s", pose_file.c_str());
        } else {
            for (size_t j = 0; j < save_poses_.size(); j++) {
                Eigen::Matrix3f R = save_poses_[j].block(0, 0, 3, 3).matrix();
                Eigen::Quaternionf quaternion(R);
                file_pose_optimized << std::fixed  
                                   << save_time_[j] << " " 
                                   << save_poses_[j](0, 3) << " " 
                                   << save_poses_[j](1, 3) << " " 
                                   << save_poses_[j](2, 3) << " "
                                   << quaternion.x() << " " 
                                   << quaternion.y() << " " 
                                   << quaternion.z() << " " 
                                   << quaternion.w()  
                                   << std::endl;
            }
            ROS_INFO("Poses saved at: %s", pose_file.c_str());
        }
    }
}
""",
    """void LidarAddRGB::save_pcd() {
    if (all_pc_.empty()) {
        ROS_WARN("No point cloud data to save");
        return;
    }

    std::string save_path = project_root_path_ + "/" + project_name_;
    std::string save_pcd_file = save_path + "/colored_pointcloud.pcd";
    std::string save_ply_file = save_path + "/colored_pointcloud.ply";
    std::string save_pcd_tmp = save_pcd_file + ".tmp";
    std::string save_ply_tmp = save_ply_file + ".tmp";

    if (!boost::filesystem::exists(save_path)) {
        boost::filesystem::create_directories(save_path);
        ROS_INFO("Created directory: %s", save_path.c_str());
    }

    const std::size_t point_count = all_pc_.size();
    const std::uintmax_t pcd_point_step = 16;
    const std::uintmax_t ply_point_step = 15;

    ROS_INFO("Saving %zu points with MetaCam strict binary writers...", point_count);

    {
        std::ofstream pcd(save_pcd_tmp, std::ios::binary | std::ios::trunc);
        if (!pcd) {
            ROS_ERROR("Cannot open temporary PCD file: %s", save_pcd_tmp.c_str());
            return;
        }

        pcd << "# .PCD v0.7 - Point Cloud Data file format\\n"
            << "VERSION 0.7\\n"
            << "FIELDS x y z rgb\\n"
            << "SIZE 4 4 4 4\\n"
            << "TYPE F F F U\\n"
            << "COUNT 1 1 1 1\\n"
            << "WIDTH " << point_count << "\\n"
            << "HEIGHT 1\\n"
            << "VIEWPOINT 0 0 0 1 0 0 0\\n"
            << "POINTS " << point_count << "\\n"
            << "DATA binary\\n";
        const std::uintmax_t pcd_header_bytes = static_cast<std::uintmax_t>(pcd.tellp());

        for (const auto& pt : all_pc_) {
            const std::uint32_t rgb = (static_cast<std::uint32_t>(pt.r) << 16) |
                                      (static_cast<std::uint32_t>(pt.g) << 8) |
                                      static_cast<std::uint32_t>(pt.b);
            pcd.write(reinterpret_cast<const char*>(&pt.x), sizeof(float));
            pcd.write(reinterpret_cast<const char*>(&pt.y), sizeof(float));
            pcd.write(reinterpret_cast<const char*>(&pt.z), sizeof(float));
            pcd.write(reinterpret_cast<const char*>(&rgb), sizeof(std::uint32_t));
        }
        pcd.close();

        const std::uintmax_t expected_size = pcd_header_bytes + point_count * pcd_point_step;
        const std::uintmax_t actual_size = boost::filesystem::file_size(save_pcd_tmp);
        if (actual_size != expected_size) {
            ROS_ERROR("PCD size check failed: expected=%ju actual=%ju", expected_size, actual_size);
            boost::filesystem::remove(save_pcd_tmp);
            return;
        }
    }

    {
        std::ofstream ply(save_ply_tmp, std::ios::binary | std::ios::trunc);
        if (!ply) {
            ROS_ERROR("Cannot open temporary PLY file: %s", save_ply_tmp.c_str());
            boost::filesystem::remove(save_pcd_tmp);
            return;
        }

        ply << "ply\\n"
            << "format binary_little_endian 1.0\\n"
            << "element vertex " << point_count << "\\n"
            << "property float x\\n"
            << "property float y\\n"
            << "property float z\\n"
            << "property uchar red\\n"
            << "property uchar green\\n"
            << "property uchar blue\\n"
            << "end_header\\n";
        const std::uintmax_t ply_header_bytes = static_cast<std::uintmax_t>(ply.tellp());

        for (const auto& pt : all_pc_) {
            ply.write(reinterpret_cast<const char*>(&pt.x), sizeof(float));
            ply.write(reinterpret_cast<const char*>(&pt.y), sizeof(float));
            ply.write(reinterpret_cast<const char*>(&pt.z), sizeof(float));
            ply.write(reinterpret_cast<const char*>(&pt.r), sizeof(std::uint8_t));
            ply.write(reinterpret_cast<const char*>(&pt.g), sizeof(std::uint8_t));
            ply.write(reinterpret_cast<const char*>(&pt.b), sizeof(std::uint8_t));
        }
        ply.close();

        const std::uintmax_t expected_size = ply_header_bytes + point_count * ply_point_step;
        const std::uintmax_t actual_size = boost::filesystem::file_size(save_ply_tmp);
        if (actual_size != expected_size) {
            ROS_ERROR("PLY size check failed: expected=%ju actual=%ju", expected_size, actual_size);
            boost::filesystem::remove(save_pcd_tmp);
            boost::filesystem::remove(save_ply_tmp);
            return;
        }
    }

    if (boost::filesystem::exists(save_pcd_file)) boost::filesystem::remove(save_pcd_file);
    if (boost::filesystem::exists(save_ply_file)) boost::filesystem::remove(save_ply_file);
    boost::filesystem::rename(save_pcd_tmp, save_pcd_file);
    boost::filesystem::rename(save_ply_tmp, save_ply_file);

    pcd_saved_ = true;
    ROS_INFO("Colored point cloud saved with strict binary layout.");
    ROS_INFO("Binary PCD: %s", save_pcd_file.c_str());
    ROS_INFO("Binary PLY: %s", save_ply_file.c_str());
    ROS_INFO("Total points: %zu", point_count);
}
""",
    "strict binary save_pcd",
)

cpp = cpp.replace(
    """ROS_INFO("Key 'a' pressed (stdin mode), but please use service: rosservice call /lidar_add_rgb/save_pcd");""",
    """ROS_INFO("Key 'a' pressed (stdin mode), saving colored point cloud...");""",
)
CPP.write_text(cpp)


MONO.write_text(
    """# Generated from /home/baobaozi/metacam/metacam_data/测绘302/info/calibration.json
calibration_source: "metacam_data/测绘302/info/calibration.json"

topic_lidar_in: /cloud_registered_body
topic_lidar_out: /point_cloud_rgb
topic_odom_in: /Odometry
topic_odom_out: /slam_pose

project_root_path: "/root/out"
save_pcd: "colored_pointcloud"
save_pcl: true
save_rosbag: false
save_rosbag_dir: $(find lidar_add_rgb)/out
save_assessment: false

pcd_down_ratio: 1
pcd_pub_hz: 100.0
image_down_ratio: 4
image_pub_hz: 5.0
sync_threshold: 0.05

extrinsic_lidar2imu_t: [0.011, 0.02329, -0.04412]
extrinsic_lidar2imu_R: [1.0, 0.0, 0.0,
                         0.0, 1.0, 0.0,
                         0.0, 0.0, 1.0]

cam0:
  T_lidar_cam: [0.8495656076401703, -0.4296977318221674, 0.3059381489104752, 0.03555416870379256,
                0.3399051849970274, 0.002444056553171814, -0.9404565808713129, -0.07422111191405201,
                0.4033642980037029, 0.9029695313569049, 0.14813286025261707, -0.0274225205922639,
                0.0, 0.0, 0.0, 1.0]
  distortion_coeffs: [0.08333266012017947, -0.013303631506791288, -0.0024319428956782983, -0.00016937515174739155]
  intrinsics: [788.3482301824239, 788.6026665521899, 1447.370027292073, 1452.9467050814167]
  resolution: [2912, 2912]
  rostopic: /camera/left/jpeg
  camera_type: fisheye

cam1:
  T_lidar_cam: [-0.8444515279231115, -0.4349290019771651, -0.31262983794028454, -0.020967288183459155,
                0.34751306206291543, -0.0007193340420554861, -0.9376745868760825, -0.07441553522257377,
                0.4075970117985137, -0.9004641705346876, 0.15175147418788193, -0.030354919504715826,
                0.0, 0.0, 0.0, 1.0]
  distortion_coeffs: [0.08226053608105237, -0.011437150514890545, -0.004097168670749255, 0.00027388399121337824]
  intrinsics: [789.6866166229506, 789.9421650323131, 1449.1495999068507, 1449.3585215359014]
  resolution: [2912, 2912]
  rostopic: /camera/right/jpeg
  camera_type: fisheye
"""
)


mid360 = MID360.read_text()
mid360 = mid360.replace(
    "    extrinsic_T: [ -0.011, -0.02329, 0.04412 ]",
    "    extrinsic_T: [ 0.011, 0.02329, -0.04412 ]",
)
MID360.write_text(mid360)

print("Applied MetaCam FAST-LIO savefix2 + calibration302 patch")
