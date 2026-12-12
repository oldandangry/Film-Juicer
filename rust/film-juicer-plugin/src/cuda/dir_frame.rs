//! Projection of the admitted spatial DIR plan.

use film_juicer_core::film::dir::frame::{self, Component, Operator};
use film_juicer_core::frame::Domain;

use super::{
    edge::Failure,
    sys::{
        FjDirBoundaryInput, FjDirGaussian, FjExtent, FjSpatialDir, FJ_DIR_OPERATOR_FIR_REFLECT,
        FJ_DIR_OPERATOR_HALF_GRID_YVV_REFLECT, FJ_DIR_OPERATOR_IDENTITY, FJ_DIR_OPERATOR_NONE,
        FJ_DIR_OPERATOR_YVV_REFLECT, FJ_STATUS_PREPARATION_FAILURE,
    },
};

const EMPTY_EXTENT: FjExtent = FjExtent {
    x: 0,
    y: 0,
    width: 0,
    height: 0,
};
const EMPTY_COMPONENT: FjDirGaussian = FjDirGaussian {
    sigma_px: 0.0,
    weight: 0.0,
    radius: 0,
    reference_operator: FJ_DIR_OPERATOR_NONE,
    feedforward: 0.0,
    feedback: [0.0; 3],
    normalization_denominator: 0.0,
    feedforward_numerator: 0.0,
    feedback_numerators: [0.0; 3],
    boundary_truncation_accuracy: 0.0,
    boundary_certification_tolerance: 0.0,
    boundary_derivation_version: 0,
    boundary_identity: 0,
};
const EMPTY_MATH: FjSpatialDir = FjSpatialDir {
    component_count: 0,
    recipe_hash: 0,
    render_extent: EMPTY_EXTENT,
    full_frame_extent: EMPTY_EXTENT,
    filter_domain_extent: EMPTY_EXTENT,
    components: [EMPTY_COMPONENT; 4],
};

fn extent(v: Domain) -> FjExtent {
    FjExtent {
        x: v.x,
        y: v.y,
        width: v.width,
        height: v.height,
    }
}

fn component(v: &Component) -> FjDirGaussian {
    let c = v.coefficients();
    FjDirGaussian {
        sigma_px: v.sigma_px(),
        weight: v.weight(),
        radius: v.radius(),
        reference_operator: match v.operator() {
            Operator::None => FJ_DIR_OPERATOR_NONE,
            Operator::Identity => FJ_DIR_OPERATOR_IDENTITY,
            Operator::FirReflect => FJ_DIR_OPERATOR_FIR_REFLECT,
            Operator::YvvReflect => FJ_DIR_OPERATOR_YVV_REFLECT,
            Operator::HalfGridYvvReflect => FJ_DIR_OPERATOR_HALF_GRID_YVV_REFLECT,
        },
        feedforward: c[0],
        feedback: [c[1], c[2], c[3]],
        normalization_denominator: c[4],
        feedforward_numerator: c[5],
        feedback_numerators: [c[6], c[7], c[8]],
        boundary_truncation_accuracy: Component::BOUNDARY_ACCURACY,
        boundary_certification_tolerance: Component::BOUNDARY_TOLERANCE,
        boundary_derivation_version: Component::BOUNDARY_VERSION,
        boundary_identity: 0,
    }
}

pub(crate) fn projection(plan: &frame::Plan) -> Result<FjSpatialDir, Failure> {
    let full = plan.full_frame_extent();
    let mut projected = EMPTY_MATH.components;
    for (item, (resolved, [width, height])) in projected
        .iter_mut()
        .zip(plan.components_with_filter_grids())
    {
        *item = component(resolved);
        let operator = resolved.operator();
        if matches!(
            operator,
            Operator::YvvReflect | Operator::HalfGridYvvReflect
        ) && item.weight > 0.0
        {
            let input = FjDirBoundaryInput {
                component: *item,
                width,
                height,
            };
            item.boundary_identity = super::dir_boundary::project(&input)
                .map_err(|_| {
                    Failure::new(
                        FJ_STATUS_PREPARATION_FAILURE,
                        "spatial DIR reflected-boundary request is invalid",
                    )
                })?
                .key()
                .value();
        }
    }
    Ok(FjSpatialDir {
        component_count: plan.component_count(),
        recipe_hash: plan.recipe_hash(),
        render_extent: extent(plan.render_extent()),
        full_frame_extent: extent(full),
        filter_domain_extent: extent(full),
        components: projected,
    })
}

pub(crate) fn failure_diagnostic(field: frame::Field) -> &'static str {
    MESSAGES[field as usize]
}

pub(crate) fn empty_math() -> FjSpatialDir {
    EMPTY_MATH
}

const MESSAGES: [&str; 13] = [
    "",
    "SpatialDirFrameFailure field=pixel_size_um",
    "SpatialDirFrameFailure field=render_extent",
    "SpatialDirFrameFailure field=full_frame_extent",
    "SpatialDirFrameFailure field=partial_render_window",
    "SpatialDirFrameFailure field=core",
    "SpatialDirFrameFailure field=tail",
    "SpatialDirFrameFailure field=component_values",
    "SpatialDirFrameFailure field=component_capacity",
    "SpatialDirFrameFailure field=radius",
    "SpatialDirFrameFailure field=iir_denominator",
    "SpatialDirFrameFailure field=iir_output",
    "SpatialDirFrameFailure field=empty_plan",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_eligible_tails_with_distinct_half_grid_boundaries() {
        for (width, height, active, half_grid) in [
            (160, 96, true, true),
            (159, 96, true, false),
            (160, 95, true, false),
            (1, 96, true, false),
            (160, 6, true, false),
            (160, 96, false, false),
        ] {
            let full = Domain {
                x: 0,
                y: 0,
                width,
                height,
            };
            let plan = frame::Plan::new(frame::Input {
                active,
                diffusion_size_um: 8.0,
                diffusion_tail_um: 36.0,
                diffusion_tail_weight: 1.0,
                pixel_size_um: 1.0,
                render_extent: full,
                full_frame_extent: full,
                recipe_hash: 1,
            })
            .unwrap();
            let Some(plan) = plan else {
                assert!(!active);
                assert_eq!(empty_math().component_count, 0);
                continue;
            };
            let prepared =
                projection(&plan).unwrap_or_else(|failure| panic!("{}", failure.diagnostic));
            assert_eq!(prepared.components[0].weight, 0.0);
            for (slot, (projected, (resolved, grid))) in prepared
                .components
                .iter()
                .zip(plan.components_with_filter_grids())
                .enumerate()
            {
                let reduced = half_grid && slot > 0;
                let stride = if reduced { 2 } else { 1 };
                assert_eq!(grid, [width / stride, height / stride]);
                assert_eq!(projected.weight, resolved.weight());
                assert_eq!(projected.sigma_px, resolved.sigma_px());
                assert_eq!(projected.radius, resolved.radius());
                assert_eq!(projected.feedforward, resolved.coefficients()[0]);
                assert_eq!(
                    projected.reference_operator,
                    if reduced {
                        FJ_DIR_OPERATOR_HALF_GRID_YVV_REFLECT
                    } else {
                        FJ_DIR_OPERATOR_YVV_REFLECT
                    }
                );
                if reduced {
                    assert_eq!(projected.radius, 0);
                    let input = FjDirBoundaryInput {
                        component: *projected,
                        width: width / stride,
                        height: height / stride,
                    };
                    assert_eq!(
                        super::super::dir_boundary::project(&input)
                            .unwrap_or_else(|failure| panic!(
                                "DIR boundary error {}",
                                failure.reason
                            ))
                            .key()
                            .value(),
                        projected.boundary_identity
                    );
                }
            }
            if half_grid {
                assert_ne!(
                    prepared.components[1].boundary_identity,
                    prepared.components[2].boundary_identity
                );
                assert_ne!(
                    prepared.components[1].boundary_identity,
                    prepared.components[3].boundary_identity
                );
                assert_ne!(
                    prepared.components[2].boundary_identity,
                    prepared.components[3].boundary_identity
                );
            }
        }
    }
}
