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
    Ray() = default;

    Ray(Point3<T> origin, Vector3<T> direction)
        : m_origin{std::move(origin)}, m_direction{std::move(direction)}
    {
    }

    [[nodiscard]] const Point3<T>& Origin() const
    {
        return m_origin;
    }

    [[nodiscard]] const Vector3<T>& Direction() const
    {
        return m_direction;
    }

    [[nodiscard]] Point3<T> At(T distance) const
    {
        return m_origin + m_direction * distance;
    }

private:
    Point3<T> m_origin;
    Vector3<T> m_direction;
};

using Rayf = Ray<float>;
using Rayd = Ray<double>;

} // namespace rad
