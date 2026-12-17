#pragma once

#include <camera_model.hpp>
#include <ifc_tools/processing/terrain_grid.hpp>
#include <method/feature/feature_error.hpp>
#include <method/method.hpp>
#include <pose.hpp>

#include <Eigen/Core>
#include <ifc_msgs/msg/autopilot_telemetry.hpp>
#include <ifc_msgs/msg/match.hpp>

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace camera_estimator
{

struct FeatureParameters
{
    Eigen::Vector3d camera_offset = Eigen::Vector3d::Zero();
    double max_range = 3000.0;
    double sd = 0.002;
};

class FeatureMethod final : public Method
{
public:
    explicit FeatureMethod(const FeatureParameters& parameters = {})
        : _parameters(parameters)
    {
    }

    std::vector<std::unique_ptr<const Error>> errors(const Batch& batch, const CameraModel& model) const override
    {
        std::vector<std::unique_ptr<const Error>> errors;

        if (!batch.terrain)
        {
            return errors;
        }

        for (const auto& message : batch.messages)
        {
            if (!sameOrigin(message.autopilot_telemetry, batch.terrain->origin()))
            {
                continue;
            }

            const auto first = Pose::fromTelemetry(message.prev_autopilot_telemetry, _parameters.camera_offset);
            const auto second = Pose::fromTelemetry(message.autopilot_telemetry, _parameters.camera_offset);

            if (!first || !second)
            {
                continue;
            }

            const std::array<Pose, 2> poses {*first, *second};
            std::vector<FeaturePoint> points;

            for (const auto& match : message.features.matches)
            {
                if (const auto point = featurePoint(poses, match, *batch.terrain, model))
                {
                    points.push_back(*point);
                }
            }

            if (!points.empty())
            {
                errors.push_back(std::make_unique<const FeatureError>(poses, points, _parameters.sd));
            }
        }

        return errors;
    }

private:
    FeatureParameters _parameters;

    std::optional<FeaturePoint> featurePoint(
        const std::array<Pose, 2>& poses, const ifc_msgs::msg::Match& match, const ifc_tools::TerrainGrid& terrain, const CameraModel& model) const
    {
        if (!match.inlier)
        {
            return std::nullopt;
        }

        const Eigen::Vector2d pixel1(match.x1, match.y1);
        const auto direction = model.ray(poses[0].attitude, pixel1);

        if (!direction)
        {
            return std::nullopt;
        }

        const auto hit = terrain.raycast(poses[0].position, *direction);

        if (!hit)
        {
            return std::nullopt;
        }

        const double range = (*hit - poses[0].position).norm();

        if (range > _parameters.max_range)
        {
            return std::nullopt;
        }

        const FeaturePoint point {pixel1, Eigen::Vector2d(match.x2, match.y2), range / direction->norm()};

        if (!FeatureError::reprojectionError(model, poses, point))
        {
            return std::nullopt;
        }

        return point;
    }

    static bool sameOrigin(const ifc_msgs::msg::AutopilotTelemetry& telemetry, const ifc_tools::TerrainOrigin& origin)
    {
        const auto& lp = telemetry.local_position;
        return lp.ref_lat == origin.ref_lat() && lp.ref_lon == origin.ref_lon() && lp.ref_alt == origin.ref_alt();
    }
};

}
