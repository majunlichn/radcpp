#pragma once

#include <rad/Math/BoundingBox.h>
#include <rad/Math/Normal.h>
#include <rad/Math/Ray.h>

#include <array>
#include <cassert>
#include <limits>
#include <optional>
#include <utility>

namespace rad
{

template <typename T>
    requires FloatingPoint<T>
struct ShapeIntersection
{
    T distance;
    Point3<T> point;
    Normal3<T> normal;
};

template <typename T>
    requires FloatingPoint<T>
class Sphere
{
public:
    using Point = Point3<T>;
    using Vector = Vector3<T>;

    Sphere() = default;

    Sphere(Point center, T radius) : m_center{std::move(center)}, m_radius{radius}
    {
        assert(m_radius >= T{0});
    }

    [[nodiscard]] const Point& Center() const
    {
        return m_center;
    }

    [[nodiscard]] T Radius() const
    {
        return m_radius;
    }

    [[nodiscard]] T SurfaceArea() const
    {
        return T{4} * Pi<T> * m_radius * m_radius;
    }

    [[nodiscard]] T Volume() const
    {
        return T{4} * Pi<T> * m_radius * m_radius * m_radius / T{3};
    }

    [[nodiscard]] bool Contains(const Point& point) const
    {
        return DistanceSquared(point, m_center) <= m_radius * m_radius;
    }

    [[nodiscard]] AABB3<T> Bounds() const
    {
        const Vector extent = Vector::Constant(m_radius);
        return AABB3<T>{m_center - extent, m_center + extent};
    }

    [[nodiscard]] std::optional<ShapeIntersection<T>> Intersect(
        const Ray<T>& ray,
        T minimumDistance = T{0},
        T maximumDistance = std::numeric_limits<T>::infinity()) const
    {
        const std::optional<T> distance =
            IntersectDistance(ray, minimumDistance, maximumDistance);
        if (!distance)
        {
            return std::nullopt;
        }

        const Point point = ray.At(*distance);
        Vector outwardNormal = point - m_center;
        if (m_radius > T{0})
        {
            outwardNormal /= m_radius;
        }
        return ShapeIntersection<T>{*distance, point, Normal3<T>{outwardNormal}};
    }

    [[nodiscard]] bool Intersects(
        const Ray<T>& ray,
        T minimumDistance = T{0},
        T maximumDistance = std::numeric_limits<T>::infinity()) const
    {
        return IntersectDistance(ray, minimumDistance, maximumDistance).has_value();
    }

private:
    [[nodiscard]] std::optional<T> IntersectDistance(
        const Ray<T>& ray, T minimumDistance, T maximumDistance) const
    {
        if (minimumDistance > maximumDistance)
        {
            return std::nullopt;
        }

        const Vector originOffset = ray.Origin() - m_center;
        const T a = ray.Direction().squaredNorm();
        const T halfB = Dot(originOffset, ray.Direction());
        const T c = originOffset.squaredNorm() - m_radius * m_radius;
        if (!(a > T{0}))
        {
            return std::nullopt;
        }

        const T discriminant = halfB * halfB - a * c;
        if (discriminant < T{0})
        {
            return std::nullopt;
        }

        const T rootDiscriminant = Sqrt(discriminant);
        T distance = (-halfB - rootDiscriminant) / a;
        if (!(distance > minimumDistance))
        {
            distance = (-halfB + rootDiscriminant) / a;
        }
        return distance > minimumDistance && distance <= maximumDistance
                   ? std::optional<T>{distance}
                   : std::nullopt;
    }

    Point m_center = Point::Zero();
    T m_radius{0};
};

using Spheref = Sphere<float>;
using Sphered = Sphere<double>;

template <typename T>
    requires FloatingPoint<T>
class Disk
{
public:
    using Point = Point3<T>;
    using Vector = Vector3<T>;

    Disk() = default;

    Disk(Point center, T radius, T innerRadius = T{0})
        : m_center{std::move(center)}, m_radius{radius}, m_innerRadius{innerRadius}
    {
        assert(m_radius >= T{0});
        assert(m_innerRadius >= T{0});
        assert(m_innerRadius <= m_radius);
    }

    [[nodiscard]] const Point& Center() const
    {
        return m_center;
    }

    [[nodiscard]] T Radius() const
    {
        return m_radius;
    }

    [[nodiscard]] T InnerRadius() const
    {
        return m_innerRadius;
    }

    [[nodiscard]] T Area() const
    {
        return Pi<T> * (m_radius * m_radius - m_innerRadius * m_innerRadius);
    }

    [[nodiscard]] AABB3<T> Bounds() const
    {
        const Vector planarExtent{m_radius, m_radius, T{0}};
        return AABB3<T>{m_center - planarExtent, m_center + planarExtent};
    }

    [[nodiscard]] std::optional<ShapeIntersection<T>> Intersect(
        const Ray<T>& ray,
        T minimumDistance = T{0},
        T maximumDistance = std::numeric_limits<T>::infinity()) const
    {
        const std::optional<T> distance =
            IntersectDistance(ray, minimumDistance, maximumDistance);
        if (!distance)
        {
            return std::nullopt;
        }

        return ShapeIntersection<T>{*distance, ray.At(*distance), Normal3<T>::UnitZ()};
    }

    [[nodiscard]] bool Intersects(
        const Ray<T>& ray,
        T minimumDistance = T{0},
        T maximumDistance = std::numeric_limits<T>::infinity()) const
    {
        return IntersectDistance(ray, minimumDistance, maximumDistance).has_value();
    }

private:
    [[nodiscard]] std::optional<T> IntersectDistance(
        const Ray<T>& ray, T minimumDistance, T maximumDistance) const
    {
        if (minimumDistance > maximumDistance || ray.Direction().z() == T{0})
        {
            return std::nullopt;
        }

        const T distance = (m_center.z() - ray.Origin().z()) / ray.Direction().z();
        if (!(distance > minimumDistance) || distance > maximumDistance)
        {
            return std::nullopt;
        }

        const T hitX = ray.Origin().x() + distance * ray.Direction().x() - m_center.x();
        const T hitY = ray.Origin().y() + distance * ray.Direction().y() - m_center.y();
        const T radiusSquared = hitX * hitX + hitY * hitY;
        if (radiusSquared > m_radius * m_radius ||
            radiusSquared < m_innerRadius * m_innerRadius)
        {
            return std::nullopt;
        }
        return distance;
    }

    Point m_center = Point::Zero();
    T m_radius{0};
    T m_innerRadius{0};
};

using Diskf = Disk<float>;
using Diskd = Disk<double>;

template <typename T>
    requires FloatingPoint<T>
class Cylinder
{
public:
    using Point = Point3<T>;
    using Vector = Vector3<T>;

    Cylinder() = default;

    Cylinder(Point center, T radius, T height)
        : m_center{std::move(center)}, m_radius{radius}, m_height{height}
    {
        assert(m_radius >= T{0});
        assert(m_height >= T{0});
    }

    [[nodiscard]] const Point& Center() const
    {
        return m_center;
    }

    [[nodiscard]] T Radius() const
    {
        return m_radius;
    }

    [[nodiscard]] T Height() const
    {
        return m_height;
    }

    [[nodiscard]] T Area() const
    {
        return T{2} * Pi<T> * m_radius * m_height;
    }

    [[nodiscard]] AABB3<T> Bounds() const
    {
        const Vector extent{m_radius, m_radius, m_height / T{2}};
        return AABB3<T>{m_center - extent, m_center + extent};
    }

    [[nodiscard]] std::optional<ShapeIntersection<T>> Intersect(
        const Ray<T>& ray,
        T minimumDistance = T{0},
        T maximumDistance = std::numeric_limits<T>::infinity()) const
    {
        const std::optional<T> distance =
            IntersectDistance(ray, minimumDistance, maximumDistance);
        if (!distance)
        {
            return std::nullopt;
        }

        const Point point = ray.At(*distance);
        Vector outwardNormal{
            point.x() - m_center.x(),
            point.y() - m_center.y(),
            T{0},
        };
        if (m_radius > T{0})
        {
            outwardNormal /= m_radius;
        }
        return ShapeIntersection<T>{*distance, point, Normal3<T>{outwardNormal}};
    }

    [[nodiscard]] bool Intersects(
        const Ray<T>& ray,
        T minimumDistance = T{0},
        T maximumDistance = std::numeric_limits<T>::infinity()) const
    {
        return IntersectDistance(ray, minimumDistance, maximumDistance).has_value();
    }

private:
    [[nodiscard]] std::optional<T> IntersectDistance(
        const Ray<T>& ray, T minimumDistance, T maximumDistance) const
    {
        if (minimumDistance > maximumDistance)
        {
            return std::nullopt;
        }

        const T originX = ray.Origin().x() - m_center.x();
        const T originY = ray.Origin().y() - m_center.y();
        const T a =
            ray.Direction().x() * ray.Direction().x() +
            ray.Direction().y() * ray.Direction().y();
        if (!(a > T{0}))
        {
            return std::nullopt;
        }

        const T halfB = originX * ray.Direction().x() + originY * ray.Direction().y();
        const T c = originX * originX + originY * originY - m_radius * m_radius;
        const T discriminant = halfB * halfB - a * c;
        if (discriminant < T{0})
        {
            return std::nullopt;
        }

        const T rootDiscriminant = Sqrt(discriminant);
        T distance = (-halfB - rootDiscriminant) / a;
        const T maximumZ = m_center.z() + m_height / T{2};
        const T minimumZ = m_center.z() - m_height / T{2};
        T hitZ = ray.Origin().z() + distance * ray.Direction().z();
        if (!(distance > minimumDistance) || distance > maximumDistance ||
            hitZ < minimumZ || hitZ > maximumZ)
        {
            distance = (-halfB + rootDiscriminant) / a;
            hitZ = ray.Origin().z() + distance * ray.Direction().z();
            if (!(distance > minimumDistance) || distance > maximumDistance ||
                hitZ < minimumZ || hitZ > maximumZ)
            {
                return std::nullopt;
            }
        }
        return distance;
    }

    Point m_center = Point::Zero();
    T m_radius{0};
    T m_height{0};
};

using Cylinderf = Cylinder<float>;
using Cylinderd = Cylinder<double>;

template <typename T>
    requires FloatingPoint<T>
class Triangle
{
public:
    using Point = Point3<T>;
    using Vector = Vector3<T>;

    Triangle() = default;

    Triangle(Point a, Point b, Point c)
        : m_vertices{std::move(a), std::move(b), std::move(c)}
    {
    }

    [[nodiscard]] const std::array<Point, 3>& Vertices() const
    {
        return m_vertices;
    }

    [[nodiscard]] const Point& Vertex(std::size_t index) const
    {
        assert(index < m_vertices.size());
        return m_vertices[index];
    }

    [[nodiscard]] T Area() const
    {
        return Cross(m_vertices[1] - m_vertices[0], m_vertices[2] - m_vertices[0]).norm() /
               T{2};
    }

    [[nodiscard]] AABB3<T> Bounds() const
    {
        AABB3<T> bounds{m_vertices[0]};
        bounds = Union(bounds, m_vertices[1]);
        bounds = Union(bounds, m_vertices[2]);
        return bounds;
    }

    [[nodiscard]] Point Barycentric(const Vector3<T>& barycentric) const
    {
        return Point{
            m_vertices[0].Coordinates() * barycentric.x() +
            m_vertices[1].Coordinates() * barycentric.y() +
            m_vertices[2].Coordinates() * barycentric.z()};
    }

    [[nodiscard]] std::optional<ShapeIntersection<T>> Intersect(
        const Ray<T>& ray,
        T minimumDistance = T{0},
        T maximumDistance = std::numeric_limits<T>::infinity()) const
    {
        const std::optional<T> distance =
            IntersectDistance(ray, minimumDistance, maximumDistance);
        if (!distance)
        {
            return std::nullopt;
        }

        const Vector geometricNormal =
            Cross(m_vertices[1] - m_vertices[0], m_vertices[2] - m_vertices[0]);
        return ShapeIntersection<T>{
            *distance, ray.At(*distance), Normal3<T>{Normalize(geometricNormal)}};
    }

    [[nodiscard]] bool Intersects(
        const Ray<T>& ray,
        T minimumDistance = T{0},
        T maximumDistance = std::numeric_limits<T>::infinity()) const
    {
        return IntersectDistance(ray, minimumDistance, maximumDistance).has_value();
    }

private:
    [[nodiscard]] std::optional<T> IntersectDistance(
        const Ray<T>& ray, T minimumDistance, T maximumDistance) const
    {
        if (minimumDistance > maximumDistance)
        {
            return std::nullopt;
        }

        const Vector edge1 = m_vertices[1] - m_vertices[0];
        const Vector edge2 = m_vertices[2] - m_vertices[0];
        const Vector perpendicular = Cross(ray.Direction(), edge2);
        const T determinant = Dot(edge1, perpendicular);
        const T determinantTolerance =
            T{16} * std::numeric_limits<T>::epsilon() * Cross(edge1, edge2).norm() *
            ray.Direction().norm();
        if (std::abs(determinant) <= determinantTolerance)
        {
            return std::nullopt;
        }

        const T inverseDeterminant = T{1} / determinant;
        const Vector originOffset = ray.Origin() - m_vertices[0];
        const T u = Dot(originOffset, perpendicular) * inverseDeterminant;
        if (u < T{0} || u > T{1})
        {
            return std::nullopt;
        }

        const Vector q = Cross(originOffset, edge1);
        const T v = Dot(ray.Direction(), q) * inverseDeterminant;
        if (v < T{0} || u + v > T{1})
        {
            return std::nullopt;
        }

        const T distance = Dot(edge2, q) * inverseDeterminant;
        return distance > minimumDistance && distance <= maximumDistance
                   ? std::optional<T>{distance}
                   : std::nullopt;
    }

    std::array<Point, 3> m_vertices{
        Point::Zero(),
        Point::Zero(),
        Point::Zero(),
    };
};

using Trianglef = Triangle<float>;
using Triangled = Triangle<double>;

} // namespace rad
