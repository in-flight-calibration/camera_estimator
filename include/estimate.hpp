#pragma once

#include <camera_model.hpp>
#include <ifc_tools/common/rotation_utils.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace camera_estimator
{

using ifc_tools::RotationUtils;

using Vector8 = Eigen::Matrix<double, 8, 1>;
using Matrix8 = Eigen::Matrix<double, 8, 8>;

struct ModelSd
{
    Eigen::Vector3d rotation = Eigen::Vector3d::Zero();
    Eigen::Vector2d focal_length = Eigen::Vector2d::Zero();
    Eigen::Vector2d principal_point = Eigen::Vector2d::Zero();
    double distortion = 0.0;

    Vector8 toVector() const
    {
        Vector8 vector;
        vector << rotation, focal_length, principal_point, distortion;
        return vector;
    }

    static ModelSd fromVector(const Vector8& vector)
    {
        return {vector.head<3>(), vector.segment<2>(3), vector.segment<2>(5), vector[7]};
    }
};

struct ModelTangent
{
    static CameraModel retract(const CameraModel& model, const Vector8& delta)
    {
        const Eigen::Vector3d rotation_delta = delta.head<3>();
        return {
            (RotationUtils::exp(rotation_delta) * model.rotation()).normalized(),
            model.focalLength() + delta.segment<2>(3),
            model.principalPoint() + delta.segment<2>(5),
            model.distortion() + delta[7]};
    }

    static Vector8 deviation(const CameraModel& model, const CameraModel& reference)
    {
        Vector8 delta;
        delta << RotationUtils::log(Eigen::Quaterniond(model.rotation() * reference.rotation().conjugate())),
            model.focalLength() - reference.focalLength(),
            model.principalPoint() - reference.principalPoint(),
            model.distortion() - reference.distortion();
        return delta;
    }
};

struct Estimate
{
    CameraModel model;
    Matrix8 covariance = Matrix8::Identity();

    ModelSd sd() const
    {
        return ModelSd::fromVector(covariance.diagonal().cwiseSqrt());
    }

    // Random-walk time update of the covariance
    void predict(double seconds, const ModelSd& process_noise)
    {
        covariance += Matrix8(process_noise.toVector().cwiseAbs2().asDiagonal()) * seconds;
    }
};

}
