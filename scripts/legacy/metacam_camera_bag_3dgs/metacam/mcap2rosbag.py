      
"""
MCAP（含 ros1msg 编码）→ ROS1 .bag 的离线转换脚本。

用法（命令行）
--------------
默认输入、输出均相对「本脚本所在目录」，与当前工作目录无关。

  python3 mcap2rosbag.py

    默认读取：<脚本目录>/data_raw.mcap
    默认生成：<脚本目录>/data_0.bag

  python3 mcap2rosbag.py -i /path/to/xxx.mcap -o /path/to/out.bag

    -i / --input   指定任意路径下的输入 .mcap
    -o / --output   指定输出 .bag 的完整路径（目录 + 文件名；父目录不存在时会创建）

环境：需 ROS1（rospy、rosbag、genpy）及 Python 包 mcap。

关于终端里 Tab 补全：Shell 只会补全「当前工作目录」里已有的文件名（或你已输入的路径前缀）。
若 data_raw.mcap 与脚本在同一目录，而你在别的目录执行命令，输入 data_ 时无法匹配，
Tab 不会补全；可先 cd 到该目录，或输入 ../脚本目录/data_ 再 Tab，或使用绝对路径。
显式 -i 的相对路径运行时会先查当前目录，再查脚本所在目录（见下方实现）。
"""
import argparse
import struct
from pathlib import Path
from mcap.reader import make_reader

try:
    import rospy
    import genpy
    import rosbag
except ImportError:
    rospy = None
    genpy = None
    rosbag = None

try:
    from rosbags.rosbag1 import Writer as Rosbags1Writer
except ImportError:
    Rosbags1Writer = None

# ---------------------------------------------------------------------------
# sensor_msgs/CompressedImage 的 ROS1 元数据（与仓库里 .msg 文件一致）
#
# 背景：foxglove 通道记的是 foxglove_msgs/CompressedImage，转换后写入 bag 的类型是
# sensor_msgs/CompressedImage。create_rosmsg_class(..., md5sum, full_text) 需要：
#   - md5sum：该类型定义字符串经 ROS 规则归一化后的 MD5，bag 里 connection 头会带它，
#             播放/校验时用来确认「序列化字节」与「类型定义」一致。
#   - full_text：genpy 用的完整定义（主消息 + 内嵌 MSG: std_msgs/Header），与 md5 同源。
# 二者通常由 `rosmsg md5 sensor_msgs/CompressedImage` 与 `rosmsg show sensor_msgs/CompressedImage` 对照得到；
# ---------------------------------------------------------------------------
SENSOR_COMPRESSED_IMAGE_MD5 = "8f7a12909da2c9d3332d540a0977563f"
SENSOR_COMPRESSED_IMAGE_FULLTEXT = b"""# This message contains a compressed image
Header header
string format
uint8[] data
================================================================================
MSG: std_msgs/Header
uint32 seq
time stamp
string frame_id
"""

def convert_foxglove_to_sensor_compressed_image(raw, seq=0):
    """
    将单条 foxglove_msgs/CompressedImage 的序列化字节转为 sensor_msgs/CompressedImage。

    foxglove_msgs/CompressedImage 二进制布局：
      time timestamp   (uint32 secs + uint32 nsecs)
      string frame_id  (uint32 len + bytes)
      uint8[] data     (uint32 len + bytes)
      string format    (uint32 len + bytes)

    sensor_msgs/CompressedImage 二进制布局：
      uint32 seq
      time stamp       (uint32 secs + uint32 nsecs)
      string frame_id  (uint32 len + bytes)
      string format    (uint32 len + bytes)
      uint8[] data     (uint32 len + bytes)
    """
    offset = 0
    # 按 foxglove 顺序解析，再按 sensor_msgs 顺序 pack 输出
    secs, nsecs = struct.unpack_from('<II', raw, offset)
    offset += 8

    frame_id_len = struct.unpack_from('<I', raw, offset)[0]
    offset += 4
    frame_id = raw[offset:offset + frame_id_len]
    offset += frame_id_len

    img_data_len = struct.unpack_from('<I', raw, offset)[0]
    offset += 4
    img_data = raw[offset:offset + img_data_len]
    offset += img_data_len

    fmt_len = struct.unpack_from('<I', raw, offset)[0]
    offset += 4
    fmt = raw[offset:offset + fmt_len]

    # sensor_msgs：Header.seq + stamp + frame_id + format + data
    out = struct.pack('<I', seq)
    out += struct.pack('<II', secs, nsecs)
    out += struct.pack('<I', frame_id_len) + frame_id
    out += struct.pack('<I', fmt_len) + fmt
    out += struct.pack('<I', img_data_len) + img_data
    return out

def create_rosmsg_class(msg_type, md5sum, full_text):
    """
    构造仅用于 rosbag 写入的轻量 genpy.Message 子类：serialize 即写出 self.data。
    md5sum / full_text 须与真实 ROS1 消息定义一致，否则回放或工具链可能校验失败。
    """
    class DynamicRosMsg(genpy.Message):
        _type = msg_type
        _md5sum = md5sum
        _full_text = full_text
        __slots__ = ['data']

        def __init__(self):
            super(DynamicRosMsg, self).__init__()

        def serialize(self, buff):
            buff.write(self.data)

    DynamicRosMsg.__name__ = msg_type.replace('/', '_')
    return DynamicRosMsg

def mcap2rosbag_with_ros(mcap_filepath, bag_filepath):
    """
    读 MCAP，仅处理 encoding == ros1msg 的通道，写入目标 bag。

    - 普通 ros1msg：schema 名 + channel 元数据 md5 + schema.data 定义，负载原样写入。
    - foxglove_msgs/CompressedImage：转为 sensor_msgs/CompressedImage 序列化字节，
      并为 Header.seq 按通道递增计数。
    时间戳使用 MCAP message.publish_time（纳秒转 rospy.Time）。
    """
    f_mcap = open(mcap_filepath, "rb")
    mcap_reader = make_reader(f_mcap)
    bag_writer = rosbag.Bag(bag_filepath, 'w')

    # 每 schema 一条可复用消息实例 + foxglove 图像通道的 seq
    seq_counters = {}
    any_ros_msgs = {}
    for schema, channel, message in mcap_reader.iter_messages():
        if schema.encoding == "ros1msg":
            if schema.name == "foxglove_msgs/CompressedImage":
                if schema.name not in any_ros_msgs:
                    rosmsg_class = create_rosmsg_class(
                        "sensor_msgs/CompressedImage",
                        SENSOR_COMPRESSED_IMAGE_MD5,
                        SENSOR_COMPRESSED_IMAGE_FULLTEXT,
                    )
                    any_ros_msgs[schema.name] = rosmsg_class()
                    seq_counters[schema.name] = 0
                seq = seq_counters[schema.name]
                any_ros_msgs[schema.name].data = convert_foxglove_to_sensor_compressed_image(message.data, seq)
                seq_counters[schema.name] += 1
                # topic = channel.topic + "/compressed"
                topic = channel.topic
            else:
                if schema.name not in any_ros_msgs:
                    rosmsg_class = create_rosmsg_class(schema.name, channel.metadata["md5sum"], schema.data)
                    any_ros_msgs[schema.name] = rosmsg_class()
                any_ros_msgs[schema.name].data = message.data
                topic = channel.topic
            bag_writer.write(topic, any_ros_msgs[schema.name], rospy.Time.from_sec(message.publish_time / 1e9))

    f_mcap.close()
    bag_writer.close()

def mcap2rosbag_with_rosbags(mcap_filepath, bag_filepath):
    """
    纯 Python 写 ROS1 bag 的版本，不依赖宿主机 ROS1。

    依赖 Python 包 mcap 和 rosbags。写入时保留原始 ros1msg 序列化负载；
    foxglove_msgs/CompressedImage 会转换为 sensor_msgs/CompressedImage。
    """
    if Rosbags1Writer is None:
        raise RuntimeError(
            "缺少 rosbags 包。请先运行: python3 -m pip install --user mcap rosbags"
        )

    def normalize_rosbags_msgtype(msgtype):
        parts = msgtype.split("/")
        if len(parts) == 2:
            return "%s/msg/%s" % (parts[0], parts[1])
        return msgtype

    connections = {}
    seq_counters = {}

    with open(mcap_filepath, "rb") as f_mcap, Rosbags1Writer(bag_filepath) as bag_writer:
        mcap_reader = make_reader(f_mcap)
        for schema, channel, message in mcap_reader.iter_messages():
            if schema.encoding != "ros1msg":
                continue

            if schema.name == "foxglove_msgs/CompressedImage":
                msgtype = "sensor_msgs/CompressedImage"
                msgdef = SENSOR_COMPRESSED_IMAGE_FULLTEXT.decode("utf-8")
                md5sum = SENSOR_COMPRESSED_IMAGE_MD5
                seq = seq_counters.get(channel.topic, 0)
                data = convert_foxglove_to_sensor_compressed_image(message.data, seq)
                seq_counters[channel.topic] = seq + 1
            else:
                msgtype = schema.name
                msgdef = schema.data.decode("utf-8") if isinstance(schema.data, bytes) else schema.data
                md5sum = channel.metadata["md5sum"]
                data = message.data

            key = (channel.topic, msgtype, md5sum)
            if key not in connections:
                connections[key] = bag_writer.add_connection(
                    channel.topic,
                    normalize_rosbags_msgtype(msgtype),
                    msgdef=msgdef,
                    md5sum=md5sum,
                )
            bag_writer.write(connections[key], message.publish_time, data)

def mcap2rosbag(mcap_filepath, bag_filepath):
    if rospy is not None and genpy is not None and rosbag is not None:
        return mcap2rosbag_with_ros(mcap_filepath, bag_filepath)
    return mcap2rosbag_with_rosbags(mcap_filepath, bag_filepath)

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="MCAP（ros1msg）→ ROS1 bag。需 ROS1 环境（rospy、rosbag、genpy）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
用法说明：
  默认输入、输出均相对「本脚本所在目录」，与当前工作目录无关。

  %(prog)s
      默认读取：<脚本目录>/data_raw.mcap
      默认生成：<脚本目录>/data_0.bag

  %(prog)s -i /data/rec/xxx.mcap -o /data/out/result.bag
      -i  指定输入 .mcap；-o  指定输出 .bag 完整路径（父目录不存在时会创建）

Tab 补全：只在当前工作目录下匹配文件名；数据在脚本目录时请先 cd 到该目录或写全路径。
""",
    )
    parser.add_argument(
        "-i", "--input",
        default=None,
        help="输入 .mcap 文件路径（默认：本脚本所在目录下的 data_raw.mcap）",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="输出 .bag 完整路径，含目录与文件名（默认：本脚本所在目录下的 data_0.bag）",
    )
    args = parser.parse_args()
    if args.input:
        mcap_path = Path(args.input).expanduser()
        if mcap_path.is_absolute():
            mcap_path = mcap_path.resolve()
        else:
            # 相对路径：与 Shell 补全一致先查 cwd；若无则再查脚本目录（与无 -i 默认一致）
            cwd_candidate = (Path.cwd() / mcap_path).resolve()
            script_candidate = (script_dir / mcap_path).resolve()
            if cwd_candidate.is_file():
                mcap_path = cwd_candidate
            elif script_candidate.is_file():
                mcap_path = script_candidate
            else:
                raise SystemExit(
                    "输入文件不存在，已尝试: %s 与 %s" % (cwd_candidate, script_candidate)
                )
    else:
        mcap_path = (script_dir / "data_raw.mcap").resolve()
    bag_path = Path(args.output).expanduser() if args.output else script_dir / "data_0.bag"
    bag_path = bag_path.resolve()
    if not mcap_path.is_file():
        raise SystemExit("输入文件不存在: %s" % (mcap_path,))
    bag_path.parent.mkdir(parents=True, exist_ok=True)
    mcap2rosbag(str(mcap_path), str(bag_path))

    
