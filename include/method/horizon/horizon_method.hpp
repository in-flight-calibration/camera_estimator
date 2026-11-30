#pragma once

#include <camera_model.hpp>
#include <method/horizon/horizon_error.hpp>
#include <method/method.hpp>
#include <pose.hpp>

#include <Eigen/Geometry>
#include <ifc_msgs/msg/stream_telemetry.hpp>

#include <cmath>
#include <memory>
#include <vector>

namespace camera_estimator
{

class HorizonMethod final : public Method
{
public:
    explicit HorizonMethod(double sd)
        : _sd(sd)
    {
    }

    std::vector<std::unique_ptr<const Error>> errors(const Batch& batch, const CameraModel&) const override
    {
        std::vector<std::unique_ptr<const Error>> errors;

        for (const auto& message : batch.messages)
        {
            if (auto error = horizonError(message))
            {
                errors.push_back(std::move(error));
            }
        }

        return errors;
    }

private:
    double _sd;

    std::unique_ptr<const HorizonError> horizonError(const ifc_msgs::msg::StreamTelemetry& message) const
    {
        const auto& horizon = message.horizon;
        const auto pose = Pose::fromTelemetry(message.autopilot_telemetry, Eigen::Vector3d::Zero());

        if (!(horizon.confidence > 0.0f) || !std::isfinite(horizon.theta) || !std::isfinite(horizon.rho)
            || horizon.image_timestamp != message.stream_info.image_timestamp || !pose)
        {
            return nullptr;
        }

        const double width = message.stream_info.size[0];
        const double height = message.stream_info.size[1];
        const double half_diagonal = 0.5 * std::hypot(width, height);
        const Eigen::Vector2d normal(-std::sin(horizon.theta), std::cos(horizon.theta));
        const Eigen::Vector2d direction(std::cos(horizon.theta), std::sin(horizon.theta));
        const Eigen::Vector2d foot = horizon.rho * normal;

        return std::make_unique<const HorizonError>(
            pose->attitude.conjugate() * Eigen::Vector3d::UnitZ(),
            std::array<Eigen::Vector2d, 2> {foot - 0.5 * direction, foot + 0.5 * direction},
            Eigen::Vector2d(2.0 * half_diagonal / width, 2.0 * half_diagonal / height),
            _sd);
    }
};

}
