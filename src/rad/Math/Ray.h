#pragma once

#include <rad/Math/Point.h>

#include <utility>

namespace rad
{

template <typename T>
    requires FloatingPoint<T>
class Ray
{
public:
    using Point = Point3<T>;
    using Vector = Vector3<T>;

    Ray() = default;

    Ray(Point origin, Vector direction)
        : m_origin{std::move(origin)}, m_direction{std::move(direction)}
    {
    }

    [[nodiscard]] const Point& Origin() const
    {
        return m_origin;
    }

    [[nodiscard]] const Vector& Direction() const
    {
        return m_direction;
    }

    [[nodiscard]] Point At(T distance) const
    {
        return m_origin + m_direction * distance;
    }

private:
    Point m_origin;
    Vector m_direction;
};

using Rayf = Ray<float>;
using Rayd = Ray<double>;

} // namespace rad
