FROM registry.cn-shanghai.aliyuncs.com/slamibot/fast_lio2:3.1

SHELL ["/bin/bash", "-lc"]

COPY patch_fastlio_edu2.py /tmp/patch_fastlio_edu2.py

RUN python3 /tmp/patch_fastlio_edu2.py \
    && source /opt/ros/melodic/setup.bash \
    && cd /root/catkin_ws \
    && catkin_make -DCMAKE_BUILD_TYPE=Release \
    && rm -f /tmp/patch_fastlio_edu2.py
