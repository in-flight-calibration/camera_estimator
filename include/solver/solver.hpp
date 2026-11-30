#pragma once

#include <camera_model.hpp>
#include <method/error.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <ceres/ceres.h>

#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace camera_estimator
{

struct SolverParameters
{
    double huber_k = 2.0;
};

template <int N>
using Parameters = Eigen::Matrix<double, N, 1>;

template <int N>
using Covariance = Eigen::Matrix<double, N, N>;

template <int N>
struct Fit
{
    Parameters<N> parameters;
    Covariance<N> covariance;

    // Distance from x in sds of this fit (Mahalanobis).
    double sds(const Parameters<N>& x) const
    {
        const Parameters<N> step = parameters - x;
        return std::sqrt(step.dot(covariance.ldlt().solve(step)));
    }
};

// Robust maximum a posteriori fit of N parameters x
class Solver
{
public:
    template <int N>
    using ModelAt = std::function<CameraModel(const Parameters<N>&)>;

    explicit Solver(const SolverParameters& parameters = {})
        : _parameters(parameters)
    {
    }

    // Minimizes Σ huber(‖error(model(x))‖²) + (x − x̂)ᵀ Σ⁻¹ (x − x̂) over x.
    //   errors  this batch's measurements, one per frame (horizon line or all feature matches), each already whitened
    //           by its sd, so ‖error‖ is in sds
    //   prior   the result of the previous batches, x̂ with covariance Σ: x is pulled towards x̂ as strongly as x̂ is
    //           certain, and parameters the errors do not observe stay at x̂
    //   start   where the iteration begins (x̂, or the previous pass of the same batch); errors undefined there are dropped
    //   model   x → camera model (horizon: roll, pitch, fx, fy; features: tangent step from the prior model)
    // Returns x and its covariance, the prior of the next batch; nullopt with fewer errors than parameters or a failed fit.
    template <int N>
    std::optional<Fit<N>> solve(const std::vector<std::unique_ptr<const Error>>& errors, const Fit<N>& prior, const Parameters<N>& start, const ModelAt<N>& model) const
    {
        const CameraModel start_model = model(start);
        Fit<N> fit {start, Covariance<N>::Zero()};
        ceres::Problem::Options problem_options;
        problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        ceres::Problem problem(problem_options);
        ceres::HuberLoss loss(_parameters.huber_k);
        int count = 0;

        for (const auto& error : errors)
        {
            if (const auto residual = error->evaluate(start_model))
            {
                const int size = static_cast<int>(residual->size());
                problem.AddResidualBlock(
                    new ceres::NumericDiffCostFunction<ErrorCost<N>, ceres::CENTRAL, ceres::DYNAMIC, N>(new ErrorCost<N> {*error, model, size}, ceres::TAKE_OWNERSHIP, size),
                    &loss,
                    fit.parameters.data());
                ++count;
            }
        }

        if (count < N)
        {
            return std::nullopt;
        }

        problem.AddResidualBlock(new ceres::NumericDiffCostFunction<PriorCost<N>, ceres::CENTRAL, N, N>(new PriorCost<N> {prior.parameters, Covariance<N>(prior.covariance.inverse()).llt().matrixU()}), nullptr, fit.parameters.data());

        ceres::Solver::Options options;
        options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
        options.logging_type = ceres::SILENT;
        ceres::Solver::Summary summary;
        ceres::Solve(options, &problem, &summary);

        if (!summary.IsSolutionUsable())
        {
            return std::nullopt;
        }

        ceres::Covariance::Options covariance_options;
        covariance_options.algorithm_type = ceres::DENSE_SVD;
        ceres::Covariance covariance(covariance_options);
        const std::vector<const double*> blocks {fit.parameters.data()};

        if (!covariance.Compute(blocks, &problem) || !covariance.GetCovarianceMatrix(blocks, fit.covariance.data()) || !fit.covariance.allFinite())
        {
            return std::nullopt;
        }

        return fit;
    }

private:
    SolverParameters _parameters;

    // An undefined error rejects the step.
    template <int N>
    struct ErrorCost
    {
        const Error& error;
        const ModelAt<N>& model;
        int size;

        bool operator()(const double* x, double* residual) const
        {
            const auto value = error.evaluate(model(Eigen::Map<const Parameters<N>>(x)));

            if (!value)
            {
                return false;
            }

            Eigen::Map<Eigen::VectorXd> output(residual, size);
            output = *value;
            return true;
        }
    };

    // U·(x − x̂) with UᵀU = Σ⁻¹, so its squared norm is the Mahalanobis distance from the prior.
    template <int N>
    struct PriorCost
    {
        Parameters<N> mean;
        Covariance<N> whitening;

        bool operator()(const double* x, double* residual) const
        {
            Eigen::Map<Parameters<N>> output(residual);
            output = whitening * (Eigen::Map<const Parameters<N>>(x) - mean);
            return true;
        }
    };
};

}
