#include <calibration.hpp>
#include <camera_model.hpp>
#include <estimate.hpp>
#include <ifc_tools/common/rotation_utils.hpp>
#include <ifc_tools/processing/terrain_grid.hpp>
#include <method/feature/feature_method.hpp>
#include <method/method.hpp>
#include <solver/solver.hpp>

#include <Eigen/Geometry>
#include <ifc_msgs/msg/stream_telemetry.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <optional>
#include <random>
#include <utility>
#include <vector>

namespace
{

using ifc_tools::RotationUtils;

constexpr double width = 1280.0;
constexpr double height = 720.0;
const Eigen::Vector3d camera_offset(0.5, -0.2, 0.3);

bool check(bool condition, const char* message)
{
    if (!condition)
    {
        std::fprintf(stderr, "FAILED: %s\n", message);
    }

    return condition;
}

ifc_tools::TerrainGrid terrain()
{
    const ifc_tools::TerrainAxis axis(-3000.0f, 10.0f, 3000.0f);
    Eigen::MatrixXd z(axis.size(), axis.size());

    for (Eigen::Index i = 0; i < z.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < z.cols(); ++j)
        {
            const double x = axis.start() + static_cast<double>(i) * axis.step();
            const double y = axis.start() + static_cast<double>(j) * axis.step();
            const double hill = 60.0 * std::exp(-((x - 300.0) * (x - 300.0) + (y + 200.0) * (y + 200.0)) / (2.0 * 400.0 * 400.0));
            z(i, j) = -(0.02 * x - 0.01 * y + hill);
        }
    }

    return ifc_tools::TerrainGrid(ifc_tools::TerrainOrigin(52.0, 21.0, 100.0), axis, axis, z);
}

std::pair<Eigen::Quaterniond, Eigen::Vector3d> pose(double t)
{
    const double radius = 500.0;
    const double rate = 25.0 / radius;
    const double heading = rate * t + std::numbers::pi / 2.0;
    const double roll = 0.3 + 0.4 * std::sin(2.0 * t);
    const double pitch = -0.1 + 0.2 * std::sin(1.7 * t + 1.0);
    const double yaw = heading + 0.15 * std::sin(2.3 * t);

    const Eigen::Quaterniond attitude = ifc_tools::RotationUtils::fromRollPitchYaw(Eigen::Vector3d(roll, pitch, yaw));
    const Eigen::Vector3d position(radius * std::cos(rate * t), radius * std::sin(rate * t), -180.0 + 10.0 * std::sin(0.4 * t));
    return {attitude, position};
}

std::optional<Eigen::Vector2d> project(const camera_estimator::CameraModel& model, const Eigen::Quaterniond& attitude, const Eigen::Vector3d& camera_position, const Eigen::Vector3d& point)
{
    const Eigen::Vector3d camera = model.optical(attitude, camera_position, point);

    if (camera.z() <= 0.0)
    {
        return std::nullopt;
    }

    const auto x = model.project(camera);

    if (!x || x->cwiseAbs().maxCoeff() > 1.0)
    {
        return std::nullopt;
    }

    return x;
}

void fill(ifc_msgs::msg::AutopilotTelemetry& telemetry, const Eigen::Quaterniond& attitude, const Eigen::Vector3d& position, const ifc_tools::TerrainOrigin& origin)
{
    telemetry.attitude.q = {static_cast<float>(attitude.x()), static_cast<float>(attitude.y()), static_cast<float>(attitude.z()), static_cast<float>(attitude.w())};
    telemetry.local_position.position = {static_cast<float>(position.x()), static_cast<float>(position.y()), static_cast<float>(position.z())};
    telemetry.local_position.ref_lat = origin.ref_lat();
    telemetry.local_position.ref_lon = origin.ref_lon();
    telemetry.local_position.ref_alt = origin.ref_alt();
}

void horizon(ifc_msgs::msg::Horizon& horizon, const camera_estimator::CameraModel& truth, const Eigen::Quaterniond& attitude, const Eigen::Vector3d& camera_position, std::mt19937& rng)
{
    const double half_diagonal = 0.5 * std::hypot(width, height);
    const Eigen::Vector3d forward = attitude * truth.rotation() * Eigen::Vector3d::UnitX();
    const double azimuth = std::atan2(forward.y(), forward.x());
    std::array<Eigen::Vector2d, 2> points;

    for (int i = 0; i < 2; ++i)
    {
        const double a = azimuth + (i == 0 ? -0.2 : 0.2);
        const Eigen::Vector3d far = camera_position + 1e7 * Eigen::Vector3d(std::cos(a), std::sin(a), 0.0);
        const Eigen::Vector2d x = truth.project(truth.optical(attitude, camera_position, far)).value_or(Eigen::Vector2d::Zero());
        points[i] = {x.x() * 0.5 * width / half_diagonal, -x.y() * 0.5 * height / half_diagonal};
    }

    const Eigen::Vector2d direction = (points[1] - points[0]).normalized();
    double theta = std::atan2(direction.y(), direction.x());
    double rho = -points[0].x() * std::sin(theta) + points[0].y() * std::cos(theta);

    if (std::abs(theta) > std::numbers::pi / 2.0)
    {
        theta -= std::copysign(std::numbers::pi, theta);
        rho = -rho;
    }

    std::normal_distribution<double> theta_noise(0.0, RotationUtils::radians(0.5));
    std::normal_distribution<double> rho_noise(0.0, 0.005);
    horizon.theta = static_cast<float>(theta + theta_noise(rng));
    horizon.rho = static_cast<float>(rho + rho_noise(rng));
    horizon.confidence = 1.0f;
}

std::vector<ifc_msgs::msg::StreamTelemetry> messages(const camera_estimator::CameraModel& truth, const ifc_tools::TerrainGrid& grid)
{
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> uniform(-0.95, 0.95);
    std::normal_distribution<double> noise(0.0, 0.0015);
    std::vector<ifc_msgs::msg::StreamTelemetry> messages;

    for (int k = 0; k < 1800; ++k)
    {
        const double t = 0.25 * k;
        const auto [attitude1, position1] = pose(t);
        const auto [attitude2, position2] = pose(t + 1.0 / 30.0);
        const Eigen::Vector3d camera_position1 = position1 + attitude1 * camera_offset;
        const Eigen::Vector3d camera_position2 = position2 + attitude2 * camera_offset;

        ifc_msgs::msg::StreamTelemetry message;
        message.complete = true;
        message.stream_info.size = {static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
        message.stream_info.image_timestamp.sec = k + 1;
        message.horizon.image_timestamp = message.stream_info.image_timestamp;
        fill(message.prev_autopilot_telemetry, attitude1, position1, grid.origin());
        fill(message.autopilot_telemetry, attitude2, position2, grid.origin());
        horizon(message.horizon, truth, attitude2, camera_position2, rng);

        for (int i = 0; i < 40; ++i)
        {
            const Eigen::Vector2d x1(uniform(rng), uniform(rng));
            const auto direction = truth.ray(attitude1, x1);

            if (!direction)
            {
                continue;
            }

            const auto hit = grid.raycast(camera_position1, *direction);

            if (!hit)
            {
                continue;
            }

            const auto x2 = project(truth, attitude2, camera_position2, *hit);

            if (!x2)
            {
                continue;
            }

            ifc_msgs::msg::Match match;
            match.x1 = static_cast<float>(x1.x() + noise(rng));
            match.y1 = static_cast<float>(x1.y() + noise(rng));
            match.x2 = static_cast<float>(x2->x() + noise(rng));
            match.y2 = static_cast<float>(x2->y() + noise(rng));
            match.inlier = true;
            message.features.matches.push_back(match);
        }

        messages.push_back(message);
    }

    return messages;
}

void print(const camera_estimator::Calibration& calibration)
{
    const camera_estimator::CameraModel& model = calibration.estimate()->model;
    const camera_estimator::ModelSd sd = calibration.estimate()->sd();
    const Eigen::Vector3d rpy = RotationUtils::degrees(RotationUtils::toRollPitchYaw(model.rotation()));
    const Eigen::Vector3d rotation_sd = RotationUtils::degrees(sd.rotation);
    std::printf("stage %u: FOV %.3f roll/pitch/yaw %+.3f/%+.3f/%+.3f (sd %.3f/%.3f/%.3f) c %+.4f/%+.4f lambda %+.4f (sd %.4f)\n",
        calibration.stage(), RotationUtils::degrees(model.fov()), rpy.x(), rpy.y(), rpy.z(), rotation_sd.x(), rotation_sd.y(), rotation_sd.z(),
        model.principalPoint().x(), model.principalPoint().y(), model.distortion(), sd.distortion);
}

std::optional<camera_estimator::Estimate> estimate(const camera_estimator::CameraModel& truth, bool fixed_principal_point)
{
    const auto grid = terrain();
    const auto all = messages(truth, grid);

    camera_estimator::CalibrationParameters parameters;
    parameters.process_noise = {};
    parameters.horizon_sd = 0.005;
    parameters.fixed_principal_point = fixed_principal_point;
    // independent 0.0015 noise on 40 matches per frame
    camera_estimator::Calibration calibration(parameters, {.camera_offset = camera_offset, .sd = 0.0015 / std::sqrt(40.0)}, {});

    for (std::size_t begin = 0; begin < all.size(); begin += 100)
    {
        camera_estimator::Batch batch;
        batch.messages.assign(all.begin() + static_cast<std::ptrdiff_t>(begin), all.begin() + static_cast<std::ptrdiff_t>(begin + 100));
        batch.terrain = grid;

        if (!check(calibration.update(batch, begin == 0), "batch update"))
        {
            return std::nullopt;
        }

        print(calibration);
    }

    check(calibration.stage() == ifc_msgs::msg::CameraInfo::STAGE_FINE_ESTIMATION, "fine estimation reached");
    return calibration.estimate();
}

}

int main()
{
    const Eigen::Quaterniond rotation = RotationUtils::fromRollPitchYaw(RotationUtils::radians(Eigen::Vector3d(2.0, -5.0, -1.0)));
    const camera_estimator::CameraModel pinhole_camera(rotation, RotationUtils::radians(65.0), width / height);
    camera_estimator::CameraModel truth(rotation, pinhole_camera.focalLength(), Eigen::Vector2d(0.01, -0.02), 0.0);
    bool ok = true;

    const auto pinhole = estimate(truth, false);
    ok &= check(pinhole.has_value(), "pinhole estimate");

    if (pinhole)
    {
        const Eigen::Vector3d error = RotationUtils::degrees(Eigen::Vector3d(RotationUtils::toRollPitchYaw(pinhole->model.rotation()) - RotationUtils::toRollPitchYaw(truth.rotation())));
        ok &= check(RotationUtils::degrees(std::abs(pinhole->model.fov() - truth.fov())) < 0.2, "FOV within 0.2 deg");
        ok &= check(error.cwiseAbs().maxCoeff() < 0.2, "rotation within 0.2 deg");
        ok &= check((pinhole->model.principalPoint() - truth.principalPoint()).cwiseAbs().maxCoeff() < 0.005, "principal point within 0.005");
        ok &= check(std::abs(pinhole->model.distortion()) < 0.005, "no distortion within 0.005");
        ok &= check(pinhole->sd().toVector().allFinite(), "finite sd");
    }

    truth = camera_estimator::CameraModel(truth.rotation(), truth.focalLength(), truth.principalPoint(), -0.08);
    const auto distorted = estimate(truth, false);
    ok &= check(distorted.has_value(), "distorted estimate");

    if (distorted)
    {
        ok &= check(RotationUtils::degrees(std::abs(distorted->model.fov() - truth.fov())) < 0.2, "distorted FOV within 0.2 deg");
        ok &= check(std::abs(distorted->model.distortion() - truth.distortion()) < 0.005, "distortion within 0.005");
    }

    truth = camera_estimator::CameraModel(truth.rotation(), truth.focalLength(), Eigen::Vector2d::Zero(), truth.distortion());
    const auto fixed = estimate(truth, true);
    ok &= check(fixed.has_value(), "fixed principal point estimate");

    if (fixed)
    {
        const Eigen::Vector3d error = RotationUtils::degrees(Eigen::Vector3d(RotationUtils::toRollPitchYaw(fixed->model.rotation()) - RotationUtils::toRollPitchYaw(truth.rotation())));
        ok &= check(error.cwiseAbs().maxCoeff() < 0.2, "fixed principal point: rotation within 0.2 deg");
        ok &= check(std::abs(fixed->model.distortion() - truth.distortion()) < 0.005, "fixed principal point: distortion within 0.005");
        ok &= check(fixed->model.principalPoint().isZero(0.0) && fixed->sd().principal_point.isZero(0.0), "principal point fixed at the centre");
    }

    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
