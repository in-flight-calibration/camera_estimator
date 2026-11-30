#pragma once

#include <Eigen/Geometry>
#include <ifc_msgs/msg/autopilot_telemetry.hpp>

#include <optional>

namespace camera_estimator
{

struct Pose
{
    Eigen::Quaterniond attitude;
    Eigen::Vector3d position;

    static std::optional<Pose> fromTelemetry(const ifc_msgs::msg::AutopilotTelemetry& telemetry, const Eigen::Vector3d& camera_offset)
    {
        const Eigen::Vector4d q(telemetry.attitude[0], telemetry.attitude[1], telemetry.attitude[2], telemetry.attitude[3]);
        const Eigen::Vector3d position(telemetry.position[0], telemetry.position[1], telemetry.position[2]);

        if (!q.allFinite() || !position.allFinite())
        {
            return std::nullopt;
        }

        const Eigen::Quaterniond attitude = Eigen::Quaterniond(q.w(), q.x(), q.y(), q.z()).normalized();
        return Pose {attitude, position + attitude * camera_offset};
    }
};

}
