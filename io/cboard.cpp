#include "cboard.hpp"

#include <cstring>
#include <iomanip>
#include <sstream>

#include "tools/crc.hpp"
#include "tools/logger.hpp"
#include "tools/yaml.hpp"

namespace io
{
namespace
{
struct __attribute__((packed)) LegacyCBoardFrame
{
  uint8_t head[2];
  uint8_t mode;
  float q[4];
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;
  uint16_t crc16;
};

static_assert(sizeof(LegacyCBoardFrame) == 43);

bool check_cboard_crc16(const std::vector<uint8_t> & frame)
{
  if (frame.size() < 2) return false;

  const uint16_t expected = tools::get_crc16(frame.data(), frame.size() - 2);
  const uint16_t received = static_cast<uint16_t>((frame[frame.size() - 2] << 8) | frame.back());
  return expected == received;
}

std::string bytes_to_hex(const uint8_t * data, size_t size)
{
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (size_t i = 0; i < size; ++i) {
    if (i) oss << ' ';
    oss << std::setw(2) << static_cast<int>(data[i]);
  }
  return oss.str();
}
}  // namespace

CBoard::CBoard(const std::string & config_path)
: mode(Mode::idle),
  shoot_mode(ShootMode::left_shoot),
  bullet_speed(0),
  ft_angle(0),
  queue_(5000)
{
  auto yaml = tools::load(config_path);
  auto com_port = tools::read<std::string>(yaml, "com_port");
  auto baudrate = tools::read<int>(yaml, "baud_rate");

  try {
    serial_.setPort(com_port);
    serial_.setBaudrate(baudrate);
    serial_.open();
    tools::logger()->info("[CBoard] Serial port opened: {}", com_port);
  } catch (const std::exception & e) {
    tools::logger()->error(
      "[CBoard] Failed to open serial {} @ {} baud: {}", com_port, baudrate, e.what());
    exit(1);
  }

  rx_buffer_.reserve(256);

  read_thread_ = std::thread(&CBoard::read_thread_func, this);

  // Wait for initial IMU data
  tools::logger()->info("[CBoard] Waiting for quaternion data...");
  queue_.pop(data_ahead_);
  queue_.pop(data_behind_);
  tools::logger()->info("[CBoard] Opened successfully.");
}

CBoard::~CBoard()
{
  quit_ = true;
  if (read_thread_.joinable()) {
    read_thread_.join();
  }
  try {
    serial_.close();
  } catch (...) {
  }
  tools::logger()->info("[CBoard] Closed.");
}

Eigen::Quaterniond CBoard::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  if (data_behind_.timestamp < timestamp) {
    data_ahead_ = data_behind_;
  }

  while (true) {
    queue_.pop(data_behind_);
    if (data_behind_.timestamp > timestamp) break;
    data_ahead_ = data_behind_;
  }

  Eigen::Quaterniond q_a = data_ahead_.q.normalized();
  Eigen::Quaterniond q_b = data_behind_.q.normalized();
  auto t_a = data_ahead_.timestamp;
  auto t_b = data_behind_.timestamp;
  auto t_c = timestamp;
  std::chrono::duration<double> t_ab = t_b - t_a;
  std::chrono::duration<double> t_ac = t_c - t_a;

  // 四元数球面线性插值 (SLERP)
  auto k = t_ac / t_ab;
  Eigen::Quaterniond q_c = q_a.slerp(k, q_b).normalized();

  return q_c;
}

void CBoard::send(Command command)
{
  // 发送数据格式:
  // [0-1] Head: 'C' 'B'
  // [2]   Control flag
  // [3]   Shoot flag
  // [4-5] Yaw (int16_t, 1e4 scale)
  // [6-7] Pitch (int16_t, 1e4 scale)
  // [8-9] Horizon Distance (int16_t, 1e4 scale)
  // [10-11] CRC16

  std::vector<uint8_t> buffer(12);

  buffer[0] = 'C';
  buffer[1] = 'B';
  buffer[2] = (command.control) ? 1 : 0;
  buffer[3] = (command.shoot) ? 1 : 0;

  int16_t yaw_data = static_cast<int16_t>(command.yaw * 1e4);
  buffer[4] = static_cast<uint8_t>((yaw_data >> 8) & 0xFF);
  buffer[5] = static_cast<uint8_t>(yaw_data & 0xFF);

  int16_t pitch_data = static_cast<int16_t>(command.pitch * 1e4);
  buffer[6] = static_cast<uint8_t>((pitch_data >> 8) & 0xFF);
  buffer[7] = static_cast<uint8_t>(pitch_data & 0xFF);

  int16_t dist_data = static_cast<int16_t>(command.horizon_distance * 1e4);
  buffer[8] = static_cast<uint8_t>((dist_data >> 8) & 0xFF);
  buffer[9] = static_cast<uint8_t>(dist_data & 0xFF);

  // Calculate CRC16 (不包括CRC16本身的2个字节)
  uint16_t crc = tools::get_crc16(buffer.data(), 10);
  buffer[10] = static_cast<uint8_t>((crc >> 8) & 0xFF);
  buffer[11] = static_cast<uint8_t>(crc & 0xFF);

  try {
    std::lock_guard<std::mutex> lock(write_mutex_);
    serial_.write(buffer);
  } catch (const std::exception & e) {
    tools::logger()->warn("[CBoard] Failed to write serial: {}", e.what());
  }
}

void CBoard::read_thread_func()
{
  tools::logger()->info("[CBoard] read_thread started.");
  int error_count = 0;
  const int MAX_ERRORS = 1000;

  while (!quit_) {
    try {
      // Read available data
      if (serial_.available()) {
        std::string str_data = serial_.read(serial_.available());
        std::vector<uint8_t> data(str_data.begin(), str_data.end());
        rx_buffer_.insert(rx_buffer_.end(), data.begin(), data.end());
      }

      // Parse complete frames from buffer
      while (rx_buffer_.size() >= 2) {
        // Look for frame header
        if (rx_buffer_[0] != 'S' || rx_buffer_[1] != 'P') {
          rx_buffer_.erase(rx_buffer_.begin());
          continue;
        }

        // Check if we have a complete frame
        // Frame structure: [S][P][Type][Data...][CRC16_H][CRC16_L]
        // IMU frame: 2(header) + 1(type) + 8(quaternion) + 2(crc) = 13 bytes
        // Status frame: 2(header) + 1(type) + 6(data) + 2(crc) = 11 bytes

        if (rx_buffer_.size() < 11) {
          break;  // Wait for more data
        }

        uint8_t frame_type = rx_buffer_[2];
        const bool possible_legacy =
          frame_type <= static_cast<uint8_t>(Mode::outpost);

        if (possible_legacy && rx_buffer_.size() >= sizeof(LegacyCBoardFrame)) {
          if (tools::check_crc16(rx_buffer_.data(), sizeof(LegacyCBoardFrame))) {
            LegacyCBoardFrame frame;
            std::memcpy(&frame, rx_buffer_.data(), sizeof(frame));
            rx_buffer_.erase(rx_buffer_.begin(), rx_buffer_.begin() + sizeof(frame));

            double w = frame.q[0];
            double x = frame.q[1];
            double y = frame.q[2];
            double z = frame.q[3];
            double magnitude_sq = x * x + y * y + z * z + w * w;
            if (std::abs(magnitude_sq - 1.0) <= 1e-2) {
              queue_.push({Eigen::Quaterniond(w, x, y, z), std::chrono::steady_clock::now()});
              mode = static_cast<Mode>(frame.mode);
              bullet_speed = frame.bullet_speed;
              error_count = 0;
            } else {
              tools::logger()->warn(
                "[CBoard] Invalid legacy quaternion: magnitude_sq = {}", magnitude_sq);
            }

            continue;
          }
        }

        size_t frame_len = 0;
        if (frame_type == 0x00) {  // IMU frame (quaternion)
          frame_len = 13;
        } else if (frame_type == 0x01) {  // Status frame
          frame_len = 11;
        } else {
          if (possible_legacy && rx_buffer_.size() < sizeof(LegacyCBoardFrame)) {
            break;  // Wait: this may be the packed legacy frame used by io/gimbal.
          }
          // Unknown frame type, skip this byte
          rx_buffer_.erase(rx_buffer_.begin());
          continue;
        }

        if (rx_buffer_.size() < frame_len) {
          break;  // Wait for complete frame
        }

        // Extract frame
        std::vector<uint8_t> frame(rx_buffer_.begin(), rx_buffer_.begin() + frame_len);

        // Verify CRC16
        if (!check_cboard_crc16(frame)) {
          if (possible_legacy && rx_buffer_.size() < sizeof(LegacyCBoardFrame)) {
            break;  // It may be a partial legacy frame, not a compact frame.
          }

          static int crc_log_count = 0;
          if (crc_log_count < 5) {
            const uint16_t expected = tools::get_crc16(frame.data(), frame.size() - 2);
            const uint16_t received_be =
              static_cast<uint16_t>((frame[frame.size() - 2] << 8) | frame.back());
            const uint16_t received_le =
              static_cast<uint16_t>((frame.back() << 8) | frame[frame.size() - 2]);
            tools::logger()->warn(
              "[CBoard] CRC16 check failed. frame=[{}], expected=0x{:04x}, received_be=0x{:04x}, "
              "received_le=0x{:04x}",
              bytes_to_hex(frame.data(), frame.size()), expected, received_be, received_le);
            crc_log_count++;
          } else {
            tools::logger()->debug("[CBoard] CRC16 check failed.");
          }
          rx_buffer_.erase(rx_buffer_.begin());
          continue;
        }

        rx_buffer_.erase(rx_buffer_.begin(), rx_buffer_.begin() + frame_len);
        error_count = 0;

        // Parse frame
        if (frame_type == 0x00) {
          parse_imu_frame(frame);
        } else if (frame_type == 0x01) {
          parse_status_frame(frame);
        }
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(1));

    } catch (const std::exception & e) {
      tools::logger()->warn("[CBoard] Serial read error: {}", e.what());
      error_count++;

      if (error_count > MAX_ERRORS) {
        tools::logger()->error("[CBoard] Too many errors, exiting read thread.");
        break;
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

  tools::logger()->info("[CBoard] read_thread stopped.");
}

void CBoard::parse_imu_frame(const std::vector<uint8_t> & data)
{
  // Frame format: [S][P][0x00][x_h][x_l][y_h][y_l][z_h][z_l][w_h][w_l][CRC_H][CRC_L]
  if (data.size() != 13) {
    tools::logger()->warn("[CBoard] Invalid IMU frame size: {}", data.size());
    return;
  }

  if (data[0] != 'S' || data[1] != 'P' || data[2] != 0x00) {
    return;
  }

  // Extract quaternion (int16_t with 1e4 scale)
  int16_t x_raw = static_cast<int16_t>((data[3] << 8) | data[4]);
  int16_t y_raw = static_cast<int16_t>((data[5] << 8) | data[6]);
  int16_t z_raw = static_cast<int16_t>((data[7] << 8) | data[8]);
  int16_t w_raw = static_cast<int16_t>((data[9] << 8) | data[10]);

  double x = x_raw / 1e4;
  double y = y_raw / 1e4;
  double z = z_raw / 1e4;
  double w = w_raw / 1e4;

  // Verify quaternion is normalized (magnitude ≈ 1)
  double magnitude_sq = x * x + y * y + z * z + w * w;
  if (std::abs(magnitude_sq - 1.0) > 1e-2) {
    tools::logger()->warn("[CBoard] Invalid quaternion: magnitude_sq = {}", magnitude_sq);
    return;
  }

  auto timestamp = std::chrono::steady_clock::now();
  Eigen::Quaterniond q(w, x, y, z);  // wxyz order
  queue_.push({q, timestamp});
}

void CBoard::parse_status_frame(const std::vector<uint8_t> & data)
{
  // Frame format: [S][P][0x01][speed_h][speed_l][mode][shoot_mode][ft_angle_h][ft_angle_l][CRC_H][CRC_L]
  if (data.size() != 11) {
    tools::logger()->warn("[CBoard] Invalid status frame size: {}", data.size());
    return;
  }

  if (data[0] != 'S' || data[1] != 'P' || data[2] != 0x01) {
    return;
  }

  // Extract status data
  int16_t speed_raw = static_cast<int16_t>((data[3] << 8) | data[4]);
  bullet_speed = speed_raw / 1e2;

  uint8_t mode_val = data[5];
  if (mode_val < static_cast<uint8_t>(Mode::outpost) + 1) {
    mode = static_cast<Mode>(mode_val);
  } else {
    tools::logger()->warn("[CBoard] Invalid mode value: {}", mode_val);
  }

  uint8_t shoot_mode_val = data[6];
  if (shoot_mode_val < static_cast<uint8_t>(ShootMode::both_shoot) + 1) {
    shoot_mode = static_cast<ShootMode>(shoot_mode_val);
  } else {
    tools::logger()->warn("[CBoard] Invalid shoot mode value: {}", shoot_mode_val);
  }

  int16_t ft_angle_raw = static_cast<int16_t>((data[7] << 8) | data[8]);
  ft_angle = ft_angle_raw / 1e4;

  // Limit logging frequency to 1Hz
  static auto last_log_time = std::chrono::steady_clock::time_point::min();
  auto now = std::chrono::steady_clock::now();
  std::chrono::duration<double> time_diff = now - last_log_time;

  if (bullet_speed > 0 && time_diff.count() >= 1.0) {
    tools::logger()->info(
      "[CBoard] Bullet speed: {:.2f} m/s, Mode: {}, Shoot mode: {}, FT angle: {:.4f} rad",
      bullet_speed, MODES[mode], SHOOT_MODES[shoot_mode], ft_angle);
    last_log_time = now;
  }
}

}  // namespace io
