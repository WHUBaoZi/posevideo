FROM registry.cn-shanghai.aliyuncs.com/slamibot/fast_livo2:3.3

SHELL ["/bin/bash", "-lc"]

COPY patch_fastlivo_edu2.py /tmp/patch_fastlivo_edu2.py

RUN python3 /tmp/patch_fastlivo_edu2.py \
    && source /opt/ros/melodic/setup.bash \
    && cd /root/catkin_ws \
    && catkin_make -DCMAKE_BUILD_TYPE=Release \
    && rm -f /tmp/patch_fastlivo_edu2.py
