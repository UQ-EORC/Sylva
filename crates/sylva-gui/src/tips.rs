// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! What each parameter of the tools means, shown when the pointer rests on
//! it: what it is, and which way to move it when a result looks wrong.

/// The explanation of the parameter shown under `label`; empty for a label that has none.
pub fn tip(label: &str) -> &'static str {
    TIPS.iter().find(|(l, _)| *l == label).map_or("", |(_, t)| t)
}

/// Every labelled parameter with its explanation.
pub const TIPS: &[(&str, &str)] = &[
    // Ground, cloth simulation.
    ("Cloth resolution (m)", "Spacing of the cloth dropped onto the inverted cloud. About 0.5 m suits most plots; smaller follows small relief more closely and takes longer."),
    ("Rigidness (1 steep to 3 flat)", "How stiff the cloth is. 1 lets it follow steep terrain; 3 keeps it flat, so that it does not sag into hollows under dense vegetation."),
    ("Height threshold (m)", "A point this close above the fitted surface is ground. Larger takes low vegetation as ground; smaller leaves ground out on rough or steep terrain."),
    // Ground, morphological filter.
    ("Cell size (m)", "Cell of the grid of lowest points that the filter works on. Smaller keeps finer relief and takes longer."),
    ("Largest window (m)", "Full width of the largest window the surface is opened with. It should exceed the footprint of the largest object that is not ground, such as a crown."),
    ("Slope", "Terrain slope (rise over run) the filter allows for: the height threshold grows by this much per metre of window. Raise it on steep ground."),
    ("Terrain model cell (m)", "Cell of the terrain model interpolated from the ground points, from which every point's height above ground is taken."),
    // Stems.
    ("Lowest slice (m)", "Bottom of the band of heights above ground in which stems are looked for. Raise it above shrubs and buttresses."),
    ("Highest slice (m)", "Top of that band. Keep it below the first branches of most trees: circles are fitted to horizontal slices of clean stem."),
    ("Smallest radius (m)", "Smallest stem radius accepted. Lower it to find saplings; raise it to leave out small stems and reject noise."),
    ("Largest radius (m)", "Largest stem radius accepted. It must exceed half the diameter of the largest tree of the plot."),
    ("Fewest slices", "Fewest slices in which a circle must be found, one above the other, for a stem to count; the slices are 0.25 m apart. Raise it to reject false stems in shrubs and foliage; lower it (to 3 at the least) where stems are short, occluded or cut by the edge of the cloud. The points of a tree whose stem is not found go to its neighbours."),
    // Segmentation.
    ("Graph voxel (m)", "The trees are grown over a graph of the cloud thinned to this spacing. Smaller separates finer structure and takes more time and memory."),
    ("Longest edge (m)", "Points farther apart than this are not joined. Raise it where crowns are sparsely sampled and parts of trees stay unassigned; lower it where neighbouring crowns run into one another."),
    ("Crown reach (m, 0 = no limit)", "Farthest a tree may reach sideways from its stem. Set it to the widest crown radius of the stand to stop a tree taking the points of a stem that was not detected."),
    ("Understorey height (m, 0 = off)", "Low vegetation away from every stem competes for points as a plant of this height would, and what it wins belongs to no tree. With 0 a tree takes all the shrubs and grass connected to it. Raise it if trees still hold understorey; lower it, or switch it off, if small trees lose their crowns to it."),
    // Understorey.
    ("Up to height (m)", "Vegetation up to this height above ground is understorey unless it is part of a tree. What belongs to no tree above it is left unclassified. Set it to the height the understorey of the stand reaches."),
    ("Trees lower than (m, 0 = none)", "A tree lower than this is understorey itself, with all its points: a shrub or a sapling that was found as a stem. 0 keeps every tree a tree."),
    // Pruning.
    ("Lowest tree kept (m)", "Trees lower than this are removed, and so are trees with no height. Stems found in shrubs and other low vegetation go with it. Lower it to keep saplings."),
    ("Least height / diameter", "A stem wider than the diameter below is removed when its height is less than this many diameters: a shrub or a stump fitted as a stem. 0 switches the test off. Raise it if squat false stems remain."),
    ("Applies above diameter (m)", "Only stems wider than this are tested for their height to diameter ratio; thinner ones are exempt, since a small tree may be squat."),
    ("Widest stem kept (m, 0 = no limit)", "Stems wider than this are removed. Set it a little above the diameter of the largest tree of the plot to drop circles fitted around vegetation."),
    ("Merge stems within (m)", "Two stems closer than this are one tree: the one with fewer points is merged into the other."),
    ("Slices of a short stem", "A stem found in fewer slices than this is short, and must reach the quality below to be kept."),
    ("Least quality of a short stem", "Quality a short stem must reach to be kept; 0 keeps them all. Raise it to drop weakly supported stems; real trees with occluded stems go with them."),
    // Structure models.
    ("Thin each tree to (m)", "Each tree is thinned to this spacing before its model is built; 0 keeps every point. Coarser is faster and loses the finest branches."),
    ("Fewest points per tree", "A tree with fewer points than this gets no model."),
    ("Lowest tree modelled (m)", "A segmented tree lower than this gets no model; 0 models them all. Stems found in shrubs and other low vegetation are given a clump of it, which fits as short, very wide cylinders. Raise it if such models remain; lower it to model small trees."),
    ("Widest cylinder (radius / DBH)", "No cylinder is wider in radius than this times the stem's diameter; 0 for no such limit. It stops circles fitted around foliage from inflating a model. Raise it for trees that are much wider below breast height, or where the stem diameters were measured too small."),
    // Pulse data.
    ("Canopy starts at (m)", "Echoes below this height above ground are not counted as canopy: it keeps the ground and low vegetation out of the gap probability."),
    ("Height bin (m)", "Thickness of the height layers of the vertical profile."),
    // Fine registration.
    ("Farthest pair (m)", "Points of the two layers farther apart than this are not paired. The layers must already agree to within about this distance."),
    ("Share of pairs kept", "The closest fraction of the pairs is used and the rest ignored: below 1 where the two layers overlap only in part or one has changed."),
    ("Work at spacing (m)", "Both layers are thinned to this spacing for the registration; 0 uses every point. The transform found is applied to every point."),
    // M3C2.
    ("Normal scale (m)", "Diameter of the neighbourhood the surface normal is fitted to. It should be large against the roughness of the surface: on rough surfaces, 20 to 25 times it."),
    ("Projection scale (m)", "Diameter of the cylinder along the normal within which the points of each epoch are averaged. Large enough to hold about 20 points of each."),
    ("Search depth (m)", "How far along the normal, either way, the other epoch is searched. It must exceed the largest change expected."),
    ("Registration error (m)", "How well the two epochs are registered to one another (one standard deviation). It is added to the level of detection, so that a change smaller than it is not reported as real."),
    // Tree change.
    ("Farthest match (m)", "Farthest apart the stem positions of one tree may be in the two epochs for it to count as the same tree."),
    ("Plot area (m²)", "Area of the plot, for the rates per hectare."),
    ("Years between", "Time between the two epochs, for the annual rates."),
    // Coregistration.
    ("Farthest pair of positions (m)", "Two scan positions farther apart than this are not registered to one another directly. Raise it where positions are widely spaced; lower it to save time in a dense survey."),
    ("Merged cloud spacing (m, 0 = every point)", "The merged cloud is thinned to this spacing. Every point of a large survey may not fit in memory."),
    ("Least reflectance (dB)", "Returns at least this strong are looked through for reflectors. Retro-reflective targets are well above 0 dB, vegetation below it. Raise it if leaves or signs are found; lower it if far targets are missed."),
    ("Else the brightest (%)", "For a scan that carries amplitude or intensity but no reflectance: the share of its strongest returns that is looked through for reflectors."),
    ("Widest target (m)", "Bright patches wider than this are not targets. Set it a little above the size of the targets used."),
    ("Fewest returns", "Bright patches with fewer returns than this are not targets. Lower it to find far ones; raise it to reject single bright returns."),
    ("Sphere diameter (mm)", "The true diameter of the spheres set out. Only spheres of this size are found, so it must be right to a few millimetres."),
    ("Farthest sphere (m)", "Spheres are looked for up to this distance from the scanner. Farther off they are hit by too few returns to be fitted well."),
    ("Fewest returns of a sphere", "Spheres with fewer returns than this are left out. Lower it to find farther ones, at the cost of false ones."),
    ("Targets agree within (m)", "How far the targets of two scans may lie from each other, once aligned, to be the same. Raise it if targets were moved by wind or found poorly; lower it where they stand close together."),
    ("Fewest shared targets", "Targets two scans must share for one to be placed on the other. Three is the least; with four, a match by chance is rare."),
    ("Threads (0 = automatic)", "Scans prepared at once. Each takes memory; automatic chooses from the cores and the free memory."),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tip_is_found_and_none_is_repeated() {
        for (k, (label, text)) in TIPS.iter().enumerate() {
            assert_eq!(tip(label), *text);
            assert!(text.len() > 20 && text.ends_with('.'), "{label}");
            assert!(TIPS[..k].iter().all(|(l, _)| l != label), "{label} is listed twice");
        }
        assert_eq!(tip("no such parameter"), "");
    }
}
