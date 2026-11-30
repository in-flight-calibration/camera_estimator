#pragma once

#include <camera_model.hpp>

#include <Eigen/Core>

#include <optional>

namespace camera_estimator
{

class Error
{
public:
    virtual ~Error() = default;

    virtual std::optional<Eigen::VectorXd> evaluate(const CameraModel& model) const = 0;
};

}
