#pragma once

#include <ifc_tools/common/camera_utils.hpp>

#include <Eigen/Geometry>

#include <cmath>
#include <optional>

namespace camera_estimator
{

class CameraModel
{
public:
    CameraModel() = default;

    CameraModel(const Eigen::Quaterniond& rotation, const Eigen::Vector2d& focal_length, const Eigen::Vector2d& principal_point, double distortion)
        : _rotation(rotation), _focal_length(focal_length), _principal_point(principal_point), _distortion(distortion)
    {
    }

    CameraModel(const Eigen::Quaterniond& rotation, double fov, double aspect_ratio)
        : _rotation(rotation)
    {
        const double fx = ifc_tools::CameraUtils::fovToFocalLength(fov);
        _focal_length = Eigen::Vector2d(fx, fx * aspect_ratio);
    }

    const Eigen::Quaterniond& rotation() const
    {
        return _rotation;
    }

    const Eigen::Vector2d& focalLength() const
    {
        return _focal_length;
    }

    const Eigen::Vector2d& principalPoint() const
    {
        return _principal_point;
    }

    double distortion() const
    {
        return _distortion;
    }

    double fov() const
    {
        return ifc_tools::CameraUtils::focalLengthToFov(_focal_length.x());
    }

    // Unprojects the normalized image pixel into an unnormalized world (NED) ray direction with a unit optical-axis component, nullopt when undefined.
    std::optional<Eigen::Vector3d> ray(const Eigen::Quaterniond& attitude, const Eigen::Vector2d& pixel) const
    {
        const Eigen::Vector2d p = (pixel - _principal_point).cwiseQuotient(_focal_length);
        const double denominator = 1.0 + _distortion * p.squaredNorm();

        if (!(denominator > 0.0))
        {
            return std::nullopt;
        }

        const Eigen::Vector3d camera(1.0, p.x() / denominator, p.y() / denominator);
        return attitude * (_rotation * camera);
    }

    // Transforms the world (NED) point into the optical frame (x right, y down, z forward) of the camera at position.
    Eigen::Vector3d optical(const Eigen::Quaterniond& attitude, const Eigen::Vector3d& position, const Eigen::Vector3d& point) const
    {
        const Eigen::Vector3d camera = _rotation.conjugate() * (attitude.conjugate() * (point - position));
        return {camera.y(), camera.z(), camera.x()};
    }

    // Projects the optical-frame point to normalized image coordinates with distortion, nullopt when undefined.
    std::optional<Eigen::Vector2d> project(const Eigen::Vector3d& camera) const
    {
        const Eigen::Vector2d p = camera.head<2>() / camera.z();
        const double discriminant = 1.0 - 4.0 * _distortion * p.squaredNorm();

        if (!(discriminant > 0.0))
        {
            return std::nullopt;
        }

        const double scale = 2.0 / (1.0 + std::sqrt(discriminant));
        return Eigen::Vector2d(scale * p.cwiseProduct(_focal_length) + _principal_point);
    }

private:
    Eigen::Quaterniond _rotation = Eigen::Quaterniond::Identity();
    Eigen::Vector2d _focal_length = Eigen::Vector2d::Ones();
    Eigen::Vector2d _principal_point = Eigen::Vector2d::Zero();
    double _distortion = 0.0;
};

}
