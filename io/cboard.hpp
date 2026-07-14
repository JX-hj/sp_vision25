#ifndef IO__CBOARD_HPP
#define IO__CBOARD_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "serial/serial.h"
#include "io/command.hpp"
#include "tools/logger.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
enum Mode
{
  idle,
  auto_aim,
  small_buff,
  big_buff,
  outpost
};
const std::vector<std::string> MODES = {"idle", "auto_aim", "small_buff", "big_buff", "outpost"};

// 哨兵专有
enum ShootMode
{
  left_shoot,
  right_shoot,
  both_shoot
};
const std::vector<std::string> SHOOT_MODES = {"left_shoot", "right_shoot", "both_shoot"};

class CBoard
{
public:
  double bullet_speed;
  Mode mode;
  ShootMode shoot_mode;
  double ft_angle;  // 无人机专有

  CBoard(const std::string & config_path);

  ~CBoard();

  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);

  void send(Command command);

private:
  struct IMUData
  {
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };

  serial::Serial serial_;
  tools::ThreadSafeQueue<IMUData> queue_;  // 必须在read_thread启动之前初始化
  IMUData data_ahead_;
  IMUData data_behind_;

  std::thread read_thread_;
  std::atomic<bool> quit_ = false;
  mutable std::mutex write_mutex_;

  std::vector<uint8_t> rx_buffer_;

  void read_thread_func();
  void parse_imu_frame(const std::vector<uint8_t> & data);
  void parse_status_frame(const std::vector<uint8_t> & data);
};

}  // namespace io

#endif  // IO__CBOARD_HPP
