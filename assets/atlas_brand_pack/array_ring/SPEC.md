# Array ring: peers around the spinning logo

When two or more devices join the same local compute array, each device shows the other members
seated around its spinning Atlas logo, and every device's rotation and glow pulse run in phase. One
member is the host, which controls the array and its clock.

Built by `../build/build_array_ring.py`. Lengths are in units of the logo diameter **D**; the PNG
layers are drawn for D = 512 px. `slot_geometry.json` holds every number below in machine-readable
form.

## Geometry

| Item | Value (in D) |
|---|---|
| Seat centre distance from logo centre | 0.80 |
| Avatar diameter | 0.26 |
| Frame ring thickness | 0.018 |
| Link from logo ring to seat | from radius 0.50 to 0.67, thickness 0.0287 (the logo's own line weight) |
| Host accent ring | radius 0.161, thickness 0.012 |
| Host tab height | 0.085 |
| Composite canvas | 2 x 2, logo centred |

Seats are evenly spaced. The first seat angle (0° = right, clockwise) is −90° for 1, 3, 5 and 6
peers, 180° for 2, and −135° for 4. Seat index 0 is the host when a peer hosts; the rest follow in
join order. More than six peers: show five and put the overflow medallion (`+N`) in the sixth seat.

Seats stay upright and do not turn with the logo: faces and initials should not spin.

## Layers

Seat layers share one canvas rule: a square whose side is 1.5 times the avatar diameter (0.39 D,
200 px at D = 512), with the avatar centred. Stack them bottom to top:

| Layer | File | Use |
|---|---|---|
| Track and links | `track_links_{1..6}` | Static; one per seat count. Or draw the lines from the geometry |
| Halo | `png/seat_halo` | Lime glow behind an active seat; its alpha follows the pulse |
| Avatar | — | The peer's picture, clipped by `seat_mask`, or the monogram medallion |
| Medallion | `seat_medallion_blank`, `svg/seat_medallion_template.svg` | Fallback when a peer has no picture: charcoal disc and the first initial in lime, system sans-serif bold, cap height about 0.35 of the avatar diameter |
| Frame | `seat_frame` (active), `seat_frame_idle` (lost link, steel), `seat_frame_joining` (dotted) | |
| Host ring | `seat_host_ring` | Second ring with three clock ticks, on the host's seat only |
| Host tab | `host_tab` | Lime tab reading HOST, centred 0.03 D below the bottom edge of the host's seat. When this device is the host, centre it 0.03 D below the bottom edge of the logo ring instead |

`host_tab` contains the word HOST; replace the text from `svg/host_tab.svg` if it is localised.

## Motion

All motion is a function of one shared clock, so devices agree without exchanging frames.

- `t` = array time in milliseconds: the host's clock as estimated on each device.
- Rotation: `angle = 360° × (t mod 6000) / 6000`. One turn every 6 s, matching the thinking spinner.
- Pulse: `p = 0.5 + 0.5 × cos(2π × (t mod 2000) / 2000)`. Three pulses per turn.
  - Logo glow alpha = `0.20 + 0.30 × p` of the spinner's glow layer.
  - Seat halo alpha = `0.10 + 0.55 × p`.
- Joining: a device eases from its own phase to the array phase over about 600 ms along the shorter
  arc. It should not jump.
- A seat appears by scaling from 0.6 to 1.0 with its link drawing outward over about 300 ms. A lost
  peer switches to the idle frame and its halo stops; remove it after the mesh declares it gone.

How devices agree on `t` is not specified here and needs a decision from whoever builds the mesh.
A workable approach is for each peer to estimate its offset to the host's monotonic clock from
round-trip timings on the existing link and smooth it; an error under about 30 ms is not visible at
these speeds.

## Compose sketch

```kotlin
// arrayTimeMs: host clock estimate, updated by the mesh layer.
val angle = (arrayTimeMs % 6000L) / 6000f * 360f
val p = 0.5f + 0.5f * cos(2f * PI.toFloat() * (arrayTimeMs % 2000L) / 2000f)

Box(Modifier.size(d * 2)) {                               // d = logo diameter
    Image(trackLinks[peers.size], Modifier.matchParentSize())
    Box(Modifier.size(d).align(Alignment.Center).graphicsLayer { rotationZ = angle }) {
        Image(glow, Modifier.requiredSize(d * 1.5f).alpha(0.20f + 0.30f * p))
        Image(logo, Modifier.matchParentSize())
    }
    slots[peers.size].forEachIndexed { i, s ->
        Seat(peers[i], haloAlpha = 0.10f + 0.55f * p,
             modifier = Modifier.size(d * 0.39f).align(Alignment.Center).offset(d * s.x, d * s.y))
    }
}
```

## Privacy

Avatars and initials are shown from data each peer sends directly over the local link. Nothing in
this kit needs a server. Whether pictures are cached after a peer leaves is a product decision this
kit does not make.

## Previews

`previews/array_ring_1_to_6.png` shows one to six peers with seat A as host, and one lost peer in
the five-peer case. `previews/array_ring_phase_sync.gif` and `.webp` show two devices in phase: the
left one is the host itself, the right one sees the host in its top seat.
