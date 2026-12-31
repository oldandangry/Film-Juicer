//! Bind the four resolved spread slots. Rust chooses each executing grid.

use film_juicer_core::film::dir::{
    spread::{Error, Filter, Plan},
    starts::Request,
};
use film_juicer_core::frame::Domain;
use super::{edge::Failure, frame::fail, sys::*};

fn extent(v: Domain) -> FjExtent {
    FjExtent {
        x: v.x,
        y: v.y,
        width: v.width,
        height: v.height,
    }
}

const EMPTY_PART: FjDirPart = FjDirPart {
    participating: 0,
    reduced: 0,
    filter: FJ_DIR_IDENTITY,
    reach: 0,
    sigma_px: 0.0,
    share: 0.0,
    factor: 0.0,
    weights: [0.0; 19],
    step: [0.0; 3],
    turn: [0.0; 9],
    start_identity: 0,
};

pub(crate) fn empty_math() -> FjSpatialDir {
    FjSpatialDir {
        active: 0,
        full_frame_extent: FjExtent {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        },
        pixel_size_um: 0.0,
        recipe_hash: 0,
        hash: 0,
        parts: [EMPTY_PART; 4],
    }
}

pub(crate) fn projection(plan: &Plan) -> Result<FjSpatialDir, Failure> {
    let mut parts = [EMPTY_PART; 4];
    for (dst, part) in parts.iter_mut().zip(&plan.parts) {
        dst.participating = u32::from(part.share > 0.0);
        dst.reduced = u32::from(part.reduced);
        dst.share = part.share;
        dst.factor = part.factor;
        dst.sigma_px = part.sigma_px;
        dst.filter = match part.filter {
            Filter::Identity => FJ_DIR_IDENTITY,
            Filter::Short => FJ_DIR_SHORT,
            Filter::Wide => {
                let [width, height] = plan.grid(part);
                dst.start_identity = Request::new(part.sigma_px, width, height)
                    .map_err(|_| fail(FJ_STATUS_PREPARATION_FAILURE, "invalid DIR start grid"))?
                    .key();
                FJ_DIR_WIDE
            }
        };
        dst.reach = part.reach as i32;
        dst.weights = part.weights;
        dst.step = part.step;
        dst.turn.copy_from_slice(part.turn.as_flattened());
    }
    Ok(FjSpatialDir {
        active: 1,
        full_frame_extent: extent(plan.extent),
        pixel_size_um: plan.pixel_size_um,
        recipe_hash: plan.recipe_hash,
        hash: plan.hash(),
        parts,
    })
}

pub(crate) fn failure_diagnostic(error: Error) -> &'static str {
    match error {
        Error::PixelSizeUm => "SpatialDirFrameFailure field=pixel_size_um",
        Error::RenderExtent => "SpatialDirFrameFailure field=render_extent",
        Error::FullFrameExtent => "SpatialDirFrameFailure field=full_frame_extent",
        Error::PartialRenderWindow => "SpatialDirFrameFailure field=partial_render_window",
        Error::Core => "SpatialDirFrameFailure field=core",
        Error::Tail => "SpatialDirFrameFailure field=tail",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use film_juicer_core::film::dir::spread::Input;

    #[test]
    fn projects_both_thresholds_and_actual_grids() {
        let full = Domain {
            x: -17,
            y: 22,
            width: 3840,
            height: 2160,
        };
        for (tail, slot, sigma, reduced) in [
            (17.94680362299816, 2, 3.0, false),
            (105.35568077830756, 3, 16.0, true),
        ] {
            let input = Input {
                active: true,
                diffusion_size_um: 20.0,
                diffusion_tail_weight: 0.03,
                diffusion_tail_um: tail,
                film_mm: 35.0,
                render_extent: full,
                full_frame_extent: full,
                recipe_hash: 91,
            };
            let plan = Plan::new(input).unwrap().unwrap();
            let [w, h] = plan.grid(&plan.parts[slot]);
            for _ in 0..2 {
                let desc = projection(&plan).map_err(|e| e.diagnostic).unwrap();
                let part = desc.parts[slot];
                assert_eq!(desc.active, 1);
                assert_eq!(part.filter, FJ_DIR_WIDE);
                assert_eq!(part.sigma_px, sigma);
                assert_eq!(part.reduced, u32::from(reduced));
                assert_eq!(
                    part.start_identity,
                    Request::new(sigma, w, h).unwrap().key()
                );
                assert_eq!(part.turn.as_slice(), plan.parts[slot].turn.as_flattened());
                assert_eq!(desc.hash, plan.hash());
            }
        }
    }
}
