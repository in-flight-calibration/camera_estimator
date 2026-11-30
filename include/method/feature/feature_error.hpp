#pragma once

#include <camera_model.hpp>
#include <method/error.hpp>
#include <pose.hpp>

#include <Eigen/Core>

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

namespace camera_estimator
{

struct FeaturePoint
{
    Eigen::Vector2d pixel1;
    Eigen::Vector2d pixel2;
    double depth;
};

class FeatureError final : public Error
{
public:
    FeatureError(const std::array<Pose, 2>& poses, const std::vector<FeaturePoint>& points, double sd)
        : _poses(poses), _points(points), _sd(sd)
    {
    }

    std::optional<Eigen::VectorXd> evaluate(const CameraModel& model) const override
    {
        Eigen::VectorXd residual(2 * _points.size());

        for (std::size_t i = 0; i < _points.size(); ++i)
        {
            const auto error = reprojectionError(model, _poses, _points[i]);

            if (!error)
            {
                return std::nullopt;
            }

            residual.segment<2>(2 * static_cast<Eigen::Index>(i)) = *error;
        }

        return residual / (_sd * std::sqrt(static_cast<double>(_points.size())));
    }

    // Point of frame 1 at its depth along the optical axis, reprojected into frame 2, minus the match in frame 2.
    static std::optional<Eigen::Vector2d> reprojectionError(const CameraModel& model, const std::array<Pose, 2>& poses, const FeaturePoint& point)
    {
        const auto direction = model.ray(poses[0].attitude, point.pixel1);

        if (!direction)
        {
            return std::nullopt;
        }

        const Eigen::Vector3d world = poses[0].position + point.depth * *direction;
        const Eigen::Vector3d camera = model.optical(poses[1].attitude, poses[1].position, world);

        if (!(camera.z() > 0.0))
        {
            return std::nullopt;
        }

        const auto pixel2 = model.project(camera);

        if (!pixel2)
        {
            return std::nullopt;
        }

        return Eigen::Vector2d(*pixel2 - point.pixel2);
    }

private:
    std::array<Pose, 2> _poses;
    std::vector<FeaturePoint> _points;
    double _sd;
};

}
