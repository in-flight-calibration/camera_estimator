#pragma once

#include <camera_model.hpp>
#include <method/error.hpp>

#include <Eigen/Core>

#include <array>
#include <optional>

namespace camera_estimator
{

class HorizonError final : public Error
{
public:
    HorizonError(const Eigen::Vector3d& gravity, const std::array<Eigen::Vector2d, 2>& points, const Eigen::Vector2d& scale, double sd)
        : _gravity(gravity), _points(points), _scale(scale), _sd(sd)
    {
    }

    std::optional<Eigen::VectorXd> evaluate(const CameraModel& model) const override
    {
        return horizonDistance(model);
    }

private:
    Eigen::Vector3d _gravity;
    std::array<Eigen::Vector2d, 2> _points;
    Eigen::Vector2d _scale;
    double _sd;

    std::optional<Eigen::VectorXd> horizonDistance(const CameraModel& model) const
    {
        const Eigen::Vector3d camera = model.rotation().conjugate() * _gravity;
        const Eigen::Vector2d slope = camera.tail<2>().cwiseQuotient(model.focalLength());
        const double offset = camera.x() - slope.dot(model.principalPoint());
        const Eigen::Vector2d normal(slope.x() * _scale.x(), -slope.y() * _scale.y());
        const double norm = normal.norm();

        if (!(norm > 0.0))
        {
            return std::nullopt;
        }

        return Eigen::VectorXd(Eigen::Vector2d(normal.dot(_points[0]) + offset, normal.dot(_points[1]) + offset) / (norm * _sd));
    }
};

}
