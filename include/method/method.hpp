#pragma once

#include <camera_model.hpp>
#include <ifc_tools/processing/terrain_grid.hpp>
#include <method/error.hpp>

#include <ifc_msgs/msg/stream_telemetry.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace camera_estimator
{

struct Batch
{
    std::vector<ifc_msgs::msg::StreamTelemetry> messages;
    std::optional<ifc_tools::TerrainGrid> terrain;
};

class Method
{
public:
    virtual ~Method() = default;

    virtual std::vector<std::unique_ptr<const Error>> errors(const Batch& batch, const CameraModel& model) const = 0;
};

}
