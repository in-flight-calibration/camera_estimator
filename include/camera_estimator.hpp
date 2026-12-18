#pragma once

#include <calibration.hpp>
#include <camera_model.hpp>
#include <estimate.hpp>
#include <ifc_tools/common/performance_monitor.hpp>
#include <ifc_tools/common/rotation_utils.hpp>
#include <ifc_tools/receiver/terrain_receiver.hpp>
#include <method/feature/feature_method.hpp>
#include <method/method.hpp>
#include <solver/solver.hpp>

#include <Eigen/Core>
#include <ifc_msgs/msg/camera_info.hpp>
#include <ifc_msgs/msg/status.hpp>
#include <ifc_msgs/msg/stream_telemetry.hpp>
#include <rclcpp/rclcpp.hpp>

#include <chrono>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace camera_estimator
{

using ifc_tools::RotationUtils;

class CameraEstimator final : public rclcpp::Node
{
public:
    CameraEstimator()
        : rclcpp::Node("camera_estimator"),
          _calibration(calibrationParameters(), featureParameters(), solverParameters()),
          _performance_monitor(std::make_shared<ifc_tools::PerformanceMonitor>("camera_estimator"))
    {
        _batch_size = static_cast<std::size_t>(declare_parameter<int>("camera_estimator.batch_size", 100));
        _debug = declare_parameter<bool>("camera_estimator.debug", false);

        _terrain = std::make_shared<ifc_tools::TerrainReceiver>(
            "camera_estimator_terrain",
            declare_parameter<std::string>("terrain_model.topic", "/terrain_model/terrain"));

        _publisher = create_publisher<ifc_msgs::msg::CameraInfo>(
            declare_parameter<std::string>("camera_estimator.topic", "/camera_estimator/camera_info"),
            rclcpp::ServicesQoS());

        _receive_group = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        _update_group = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

        rclcpp::SubscriptionOptions options;
        options.callback_group = _receive_group;
        _subscription = create_subscription<ifc_msgs::msg::StreamTelemetry>(
            declare_parameter<std::string>("stream_telemetry.topic", "/stream_telemetry/stream_telemetry"),
            rclcpp::ServicesQoS(),
            [this](const ifc_msgs::msg::StreamTelemetry& message) { receive(message); },
            options);

        _timer = create_wall_timer(
            std::chrono::milliseconds(declare_parameter<int>("camera_estimator.update_ms", 1000)),
            [this]() { update(); },
            _update_group);

        const std::string performance_topic = declare_parameter<std::string>("camera_estimator.performance_topic", "/camera_estimator/performance");

        if (!performance_topic.empty())
        {
            _performance_monitor->setTopic(performance_topic);
        }
    }

    std::vector<rclcpp::Node::SharedPtr> children() const
    {
        return {_terrain, _performance_monitor};
    }

private:
    Calibration _calibration;
    std::size_t _batch_size = 0;
    bool _debug = false;

    std::mutex _mutex;
    std::vector<ifc_msgs::msg::StreamTelemetry> _buffer;
    bool _reset = false;

    std::shared_ptr<ifc_tools::TerrainReceiver> _terrain;
    std::shared_ptr<ifc_tools::PerformanceMonitor> _performance_monitor;
    rclcpp::CallbackGroup::SharedPtr _receive_group;
    rclcpp::CallbackGroup::SharedPtr _update_group;
    rclcpp::Publisher<ifc_msgs::msg::CameraInfo>::SharedPtr _publisher;
    rclcpp::Subscription<ifc_msgs::msg::StreamTelemetry>::SharedPtr _subscription;
    rclcpp::TimerBase::SharedPtr _timer;

    Eigen::Vector3d vectorParameter(const std::string& name)
    {
        const auto values = declare_parameter<std::vector<double>>(name, {0.0, 0.0, 0.0});

        if (values.size() != 3)
        {
            throw std::invalid_argument(name + " must have 3 elements");
        }

        return {values[0], values[1], values[2]};
    }

    CalibrationParameters calibrationParameters()
    {
        CalibrationParameters parameters;
        parameters.initial.fov = RotationUtils::radians(declare_parameter<double>("camera_estimator.initial.fov_deg", RotationUtils::degrees(parameters.initial.fov)));
        parameters.initial.roll_pitch_yaw = RotationUtils::radians(vectorParameter("camera_estimator.initial.roll_pitch_yaw_deg"));
        ModelSd& initial_sd = parameters.initial.sd;
        initial_sd.rotation.setConstant(RotationUtils::radians(declare_parameter<double>("camera_estimator.initial.rotation_sd_deg", RotationUtils::degrees(initial_sd.rotation.x()))));
        initial_sd.focal_length.setConstant(declare_parameter<double>("camera_estimator.initial.focal_length_sd", initial_sd.focal_length.x()));
        initial_sd.principal_point.setConstant(declare_parameter<double>("camera_estimator.initial.principal_point_sd", initial_sd.principal_point.x()));
        initial_sd.distortion = declare_parameter<double>("camera_estimator.initial.distortion_sd", initial_sd.distortion);
        parameters.horizon_convergence = declare_parameter<double>("camera_estimator.horizon.convergence", parameters.horizon_convergence);
        parameters.horizon_sd = declare_parameter<double>("camera_estimator.horizon.sd", parameters.horizon_sd);
        parameters.passes = declare_parameter<int>("camera_estimator.feature.passes", parameters.passes);
        parameters.feature_convergence = declare_parameter<double>("camera_estimator.feature.convergence", parameters.feature_convergence);
        parameters.fixed_principal_point = declare_parameter<bool>("camera_estimator.fixed_principal_point", parameters.fixed_principal_point);
        ModelSd& process_noise = parameters.process_noise;
        process_noise.rotation.setConstant(RotationUtils::radians(declare_parameter<double>("camera_estimator.process_noise.rotation_deg", RotationUtils::degrees(process_noise.rotation.x()))));
        process_noise.focal_length.setConstant(declare_parameter<double>("camera_estimator.process_noise.focal_length", process_noise.focal_length.x()));
        process_noise.principal_point.setConstant(declare_parameter<double>("camera_estimator.process_noise.principal_point", process_noise.principal_point.x()));
        process_noise.distortion = declare_parameter<double>("camera_estimator.process_noise.distortion", process_noise.distortion);

        if (parameters.fixed_principal_point && !(initial_sd.principal_point.isZero(0.0) && process_noise.principal_point.isZero(0.0)))
        {
            RCLCPP_WARN(get_logger(), "fixed principal point: initial.principal_point_sd and process_noise.principal_point should be 0, using 0");
            initial_sd.principal_point.setZero();
            process_noise.principal_point.setZero();
        }

        return parameters;
    }

    FeatureParameters featureParameters()
    {
        FeatureParameters parameters;
        parameters.camera_offset = vectorParameter("camera.offset");
        parameters.max_range = declare_parameter<double>("camera_estimator.feature.max_range_m", parameters.max_range);
        parameters.sd = declare_parameter<double>("camera_estimator.feature.sd", parameters.sd);
        return parameters;
    }

    SolverParameters solverParameters()
    {
        SolverParameters parameters;
        parameters.huber_k = declare_parameter<double>("camera_estimator.huber_k", parameters.huber_k);
        return parameters;
    }

    void receive(const ifc_msgs::msg::StreamTelemetry& message)
    {
        std::scoped_lock lock(_mutex);

        if (message.stream_info.reset)
        {
            _buffer.clear();
            _reset = true;
        }

        if (message.complete && !message.features.frozen)
        {
            _buffer.push_back(message);
        }
    }

    void update()
    {
        Batch batch;
        bool reset = false;

        {
            std::scoped_lock lock(_mutex);

            if (_buffer.size() >= _batch_size)
            {
                batch.messages.swap(_buffer);
                reset = std::exchange(_reset, false);
            }
        }

        if (batch.messages.empty())
        {
            return;
        }

        if (const auto grid = _terrain->grid())
        {
            batch.terrain = *grid;
        }

        const auto begin = std::chrono::steady_clock::now();
        _performance_monitor->start();
        const bool updated = _calibration.update(batch, reset);
        _performance_monitor->stop();

        if (!updated)
        {
            if (_calibration.errorCount() == 0)
            {
                RCLCPP_WARN(get_logger(), "no errors found (size: %zu, stage: %u, terrain %s)",
                    batch.messages.size(), _calibration.stage(), batch.terrain ? "ok" : "nok");
            }

            return;
        }

        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        _publisher->publish(cameraInfo());

        if (_debug)
        {
            log(batch.messages.size(), seconds);
        }
    }

    // NaN before the first estimate.
    ifc_msgs::msg::CameraInfo cameraInfo()
    {
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();

        ifc_msgs::msg::CameraInfo message;
        message.header.stamp = now();
        message.status.value = _calibration.estimate() ? ifc_msgs::msg::Status::VALID : ifc_msgs::msg::Status::INVALID;
        message.stage = _calibration.stage();
        message.rotation.fill(nan);
        message.rotation_sd.fill(nan);
        message.focal_length.fill(nan);
        message.focal_length_sd.fill(nan);
        message.principal_point.fill(nan);
        message.principal_point_sd.fill(nan);
        message.distortion = nan;
        message.distortion_sd = nan;

        if (!_calibration.estimate())
        {
            return message;
        }

        const CameraModel& model = _calibration.estimate()->model;
        const ModelSd sd = _calibration.estimate()->sd();
        const Eigen::Quaterniond& q = model.rotation();
        message.rotation = {static_cast<float>(q.x()), static_cast<float>(q.y()), static_cast<float>(q.z()), static_cast<float>(q.w())};

        for (int i = 0; i < 3; ++i)
        {
            message.rotation_sd[i] = static_cast<float>(sd.rotation[i]);
        }

        for (int i = 0; i < 2; ++i)
        {
            message.focal_length[i] = static_cast<float>(model.focalLength()[i]);
            message.focal_length_sd[i] = static_cast<float>(sd.focal_length[i]);
            message.principal_point[i] = static_cast<float>(model.principalPoint()[i]);
            message.principal_point_sd[i] = static_cast<float>(sd.principal_point[i]);
        }

        message.distortion = static_cast<float>(model.distortion());
        message.distortion_sd = static_cast<float>(sd.distortion);
        return message;
    }

    void log(std::size_t frames, double seconds) const
    {
        const CameraModel& model = _calibration.estimate()->model;
        const ModelSd sd = _calibration.estimate()->sd();
        const Eigen::Vector3d rpy = RotationUtils::degrees(RotationUtils::toRollPitchYaw(model.rotation()));
        const Eigen::Vector3d rotation_sd = RotationUtils::degrees(sd.rotation);
        const double fx = model.focalLength().x();
        const double fov_sd = RotationUtils::degrees(2.0 * sd.focal_length.x() / (1.0 + fx * fx));
        RCLCPP_INFO(get_logger(),
            "stage %u frames %zu errors %zu passes %d | FOV %.2f deg (sd %.3f) | roll/pitch/yaw %+.2f/%+.2f/%+.2f deg (sd %.3f/%.3f/%.3f) "
            "| c %+.4f/%+.4f (sd %.4f/%.4f) | fy/fx %.4f | lambda %+.4f (sd %.4f) | %.2f s",
            _calibration.stage(), frames, _calibration.errorCount(), _calibration.passCount(),
            RotationUtils::degrees(model.fov()), fov_sd, rpy.x(), rpy.y(), rpy.z(), rotation_sd.x(), rotation_sd.y(), rotation_sd.z(),
            model.principalPoint().x(), model.principalPoint().y(), sd.principal_point.x(), sd.principal_point.y(),
            model.focalLength().y() / fx, model.distortion(), sd.distortion, seconds);
    }
};

}
