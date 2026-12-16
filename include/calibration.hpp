#pragma once

#include <camera_model.hpp>
#include <estimate.hpp>
#include <ifc_tools/common/camera_utils.hpp>
#include <ifc_tools/common/rotation_utils.hpp>
#include <method/feature/feature_method.hpp>
#include <method/horizon/horizon_method.hpp>
#include <solver/solver.hpp>

#include <Eigen/Core>
#include <ifc_msgs/msg/camera_info.hpp>
#include <ifc_msgs/msg/stream_telemetry.hpp>
#include <rclcpp/time.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace camera_estimator
{

using ifc_tools::RotationUtils;

struct InitialGuess
{
    Eigen::Vector3d roll_pitch_yaw = Eigen::Vector3d::Zero();
    double fov = RotationUtils::radians(60.0);
    ModelSd sd {Eigen::Vector3d::Constant(RotationUtils::radians(10.0)), Eigen::Vector2d::Constant(0.5), Eigen::Vector2d::Constant(0.05), 0.1};
};

struct CalibrationParameters
{
    InitialGuess initial;
    double horizon_convergence = 1.0;
    double horizon_sd = 0.1;
    int passes = 2;
    double feature_convergence = 1.0;
    bool fixed_principal_point = false;
    ModelSd process_noise {Eigen::Vector3d::Constant(RotationUtils::radians(0.018)), Eigen::Vector2d::Constant(3e-5), Eigen::Vector2d::Constant(3e-4), 1e-4};
};

class Calibration
{
public:
    Calibration(const CalibrationParameters& parameters, const FeatureParameters& features, const SolverParameters& solver)
        : _parameters(parameters), _horizon_method(parameters.horizon_sd), _feature_method(features), _solver(solver)
    {
    }

    bool update(const Batch& batch, bool reset)
    {
        if (reset)
        {
            _state = State::Uninitialized;
        }

        const rclcpp::Time time(batch.messages.back().stream_info.image_timestamp);

        switch (_state)
        {
            case State::Uninitialized:
                initialize(batch.messages.front());
                _time = time;
                return updateHorizon(batch);

            case State::Horizon:
                _time = time;
                return updateHorizon(batch);

            case State::Features:
                _estimate->predict((time - _time).seconds(), _parameters.process_noise);
                _time = time;
                return _parameters.fixed_principal_point ? updateFeatures<6>(batch) : updateFeatures<8>(batch);
        }

        return false;
    }

    const std::optional<Estimate>& estimate() const
    {
        return _estimate;
    }

    std::uint8_t stage() const
    {
        return _stage;
    }

    std::size_t errorCount() const
    {
        return _error_count;
    }

    int passCount() const
    {
        return _pass_count;
    }

private:
    enum class State
    {
        Uninitialized,
        Horizon,
        Features
    };

    CalibrationParameters _parameters;
    HorizonMethod _horizon_method;
    FeatureMethod _feature_method;
    Solver _solver;

    State _state = State::Uninitialized;
    Fit<4> _horizon;  // roll, pitch, fx, fy
    std::optional<Estimate> _estimate;
    rclcpp::Time _time;
    std::uint8_t _stage = ifc_msgs::msg::CameraInfo::STAGE_INITIAL_INVALID;
    std::size_t _error_count = 0;
    int _pass_count = 0;

    void initialize(const ifc_msgs::msg::StreamTelemetry& message)
    {
        const InitialGuess& initial = _parameters.initial;
        const double aspect_ratio = static_cast<double>(message.stream_info.size[0]) / message.stream_info.size[1];
        const double fx = ifc_tools::CameraUtils::fovToFocalLength(initial.fov);
        _horizon.parameters = {initial.roll_pitch_yaw.x(), initial.roll_pitch_yaw.y(), fx, fx * aspect_ratio};
        _horizon.covariance = Eigen::Vector4d(initial.sd.rotation.x(), initial.sd.rotation.y(), initial.sd.focal_length.x(), initial.sd.focal_length.y()).cwiseAbs2().asDiagonal();
        _estimate = horizonToEstimate();
        _state = State::Horizon;
        _stage = ifc_msgs::msg::CameraInfo::STAGE_INITIAL_GUESS;
    }

    bool updateHorizon(const Batch& batch)
    {
        const auto errors = _horizon_method.errors(batch, _estimate->model);
        _error_count = errors.size();
        const auto fit = _solver.solve<4>(errors, _horizon, _horizon.parameters, [this](const Eigen::Vector4d& x) { return horizonModel(x); });

        if (!fit)
        {
            return false;
        }

        const double step_sds = fit->sds(_horizon.parameters);
        _horizon = *fit;
        _estimate = horizonToEstimate();
        _stage = ifc_msgs::msg::CameraInfo::STAGE_ROUGH_ESTIMATION;

        if (step_sds < _parameters.horizon_convergence)
        {
            _state = State::Features;
        }

        return true;
    }

    template <int N>
    static Eigen::Matrix<double, 8, N> fittedParameters()
    {
        if constexpr (N == 8)
        {
            return Eigen::Matrix<double, 8, 8>::Identity();
        }
        else
        {
            static_assert(N == 6);
            Eigen::Matrix<double, 8, 6> fitted = Eigen::Matrix<double, 8, 6>::Zero();
            fitted.topLeftCorner<5, 5>().setIdentity();
            fitted(7, 5) = 1.0;
            return fitted;
        }
    }

    template <int N>
    bool updateFeatures(const Batch& batch)
    {
        // x is the tangent step from the current model, so the prior is x̂ = 0 with the current covariance.
        const CameraModel prior_model = _estimate->model;
        const Eigen::Matrix<double, 8, N> fitted = fittedParameters<N>();
        const Fit<N> prior {Parameters<N>::Zero(), fitted.transpose() * _estimate->covariance * fitted};
        const auto model = [&prior_model, &fitted](const Parameters<N>& x) { return ModelTangent::retract(prior_model, fitted * x); };
        Fit<N> posterior = prior;

        for (_pass_count = 1; _pass_count <= _parameters.passes; ++_pass_count)
        {
            const auto errors = _feature_method.errors(batch, model(posterior.parameters));
            _error_count = errors.size();
            const auto fit = _solver.solve<N>(errors, prior, posterior.parameters, model);

            if (!fit)
            {
                return false;
            }

            // A short step leaves the ray-cast depths as they were, so another pass would not move the model.
            const bool converged = fit->sds(posterior.parameters) < _parameters.feature_convergence;
            posterior = *fit;

            if (converged)
            {
                break;
            }
        }

        _estimate = Estimate {model(posterior.parameters), fitted * posterior.covariance * fitted.transpose()};
        _stage = ifc_msgs::msg::CameraInfo::STAGE_FINE_ESTIMATION;
        return true;
    }

    CameraModel horizonModel(const Eigen::Vector4d& x) const
    {
        const Eigen::Vector3d roll_pitch_yaw(x[0], x[1], _parameters.initial.roll_pitch_yaw.z());
        return {RotationUtils::fromRollPitchYaw(roll_pitch_yaw), x.tail<2>(), Eigen::Vector2d::Zero(), 0.0};
    }

    // The horizon model with the initial sd: the horizon is biased by the parameters it keeps fixed and by the skyline,
    // so it only gives the feature stage its starting point.
    Estimate horizonToEstimate() const
    {
        return {horizonModel(_horizon.parameters), _parameters.initial.sd.toVector().cwiseAbs2().asDiagonal()};
    }
};

}
