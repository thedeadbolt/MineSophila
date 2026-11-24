
### Touch and clearance (ADR 0034)

- `senses.touch` (`left`, `front`, `right`) says which antenna probes, 0.7 blocks from the
  body's centre, end in a wall. It is a sense, sent to every connection.
- `truth.clearance` (privileged connections only) gives nine rays at −80° to +80° off the
  body's yaw. Each has `wall_blocks` and `drop_blocks`, the distance from the body's surface
  to the first wall and the first drop, at most 6. Clip tick labels carry the same rays as
  `tick_labels.clearance`.
