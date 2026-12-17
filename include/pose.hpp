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
        const auto& att = telemetry.attitude;
        const auto& lp = telemetry.local_position;
        const Eigen::Vector4d q(att.q[0], att.q[1], att.q[2], att.q[3]);
        const Eigen::Vector3d position(lp.position[0], lp.position[1], lp.position[2]);

        if (!q.allFinite() || !position.allFinite())
        {
            return std::nullopt;
        }

        const Eigen::Quaterniond attitude = Eigen::Quaterniond(q.w(), q.x(), q.y(), q.z()).normalized();
        return Pose {attitude, position + attitude * camera_offset};
    }
};

}
