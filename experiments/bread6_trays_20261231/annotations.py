"""Visual review of the local JPEGs. Coordinates refer to upright, visible bread in pixels.

Keys are immutable source IDs. 'candidate' requires review before any future fit.
'test' and 'challenge' stay out of training. 'reference' includes previously seen
photographer groups and partial-label scenes, and is excluded from metrics.
"""

# source, catalog class, partition, condition, visible xyxy rectangles
LABELS = [
    ("133063068", 8, "candidate", "decorated_pair", [
        (143, 373, 251, 482), (238, 319, 339, 418)]),
    ("18895862", 11, "candidate", "single", [(62, 129, 245, 341)]),
    ("143720317", 11, "candidate", "single", [(58, 95, 467, 417)]),
    ("54793061", 12, "candidate", "single", [(13, 103, 489, 599)]),
    ("892658", 12, "candidate", "single", [(110, 82, 386, 261)]),
    ("75970469", 12, "candidate", "single", [(41, 72, 268, 224)]),
    ("66120568", 13, "candidate", "open_paper", [(124, 27, 364, 220)]),
    ("10276860", 17, "candidate", "touching", [
        (37, 86, 236, 224), (245, 82, 441, 216), (135, 173, 376, 367)]),
    ("44f02b46c4fccb8a", 19, "candidate", "touching", [
        (242, 55, 440, 201), (364, 29, 581, 189)]),
    ("46978763864e9e03", 19, "candidate", "single", [(51, 53, 371, 220)]),

    ("642720", 8, "test", "three_on_plate", [
        (169, 0, 359, 187), (22, 109, 241, 312), (267, 124, 487, 336)]),
    ("122214554", 11, "test", "stacked", [
        (203, 56, 299, 142), (114, 96, 238, 167), (270, 101, 387, 167),
        (73, 147, 197, 224), (196, 156, 312, 222), (322, 154, 430, 221),
        (24, 205, 140, 283), (148, 213, 264, 284), (263, 210, 367, 275),
        (365, 213, 477, 275)]),
    ("178410026", 12, "test", "baking_tray", [
        (65, 85, 131, 142), (126, 95, 189, 155), (179, 99, 237, 160),
        (233, 94, 291, 159), (284, 91, 349, 152), (346, 87, 420, 143),
        (55, 132, 126, 196), (121, 152, 187, 225), (184, 161, 246, 232),
        (281, 148, 347, 221), (346, 136, 421, 205), (69, 206, 134, 285),
        (169, 231, 259, 295), (271, 224, 336, 303), (347, 205, 422, 283)]),
    ("177796583", 13, "test", "clear_film", [(171, 128, 357, 243)]),
    ("127131919", 17, "test", "pair_on_plate", [(99, 171, 260, 335), (255, 165, 421, 342)]),
    ("155150983", 19, "test", "single", [(123, 3, 449, 336)]),

    # Product variants are not interchangeable with the shop's SKUs.
    ("203968432", 8, "challenge", "chip_muffins_plastic_tray", [
        (114, 52, 248, 188), (253, 56, 387, 188), (109, 193, 248, 334), (252, 195, 390, 335)]),
    ("64319199", 13, "challenge", "green_melonpan_clear_film", [(127, 104, 399, 350)]),
    ("143177943", 13, "challenge", "printed_bag_partial_visibility", [(320, 118, 449, 295)]),
    ("15854705", 8, "challenge", "chip_muffin", [(136, 56, 376, 292)]),

    ("181961422", 11, "reference", "test_author", [(41, 61, 424, 297)]),
    ("202117472", 8, "reference", "validation_author", [(101, 278, 358, 508)]),
    ("163933187", 8, "reference", "validation_author", [(139, 51, 304, 209)]),
    ("164104926", 17, "reference", "validation_author", [(99, 125, 240, 250), (259, 123, 404, 250)]),
    ("114815288", 17, "reference", "target_only", [(228, 57, 293, 118), (285, 56, 357, 114)]),
    ("70660225", 17, "reference", "target_only", [
        (138, 44, 185, 63), (183, 47, 232, 65), (228, 47, 273, 66), (289, 55, 331, 73),
        (118, 59, 172, 79), (176, 62, 228, 83), (295, 70, 345, 91),
        (116, 77, 176, 102), (190, 79, 248, 104), (248, 77, 305, 104), (305, 88, 359, 113),
        (182, 102, 247, 135), (274, 100, 334, 127), (329, 118, 393, 151), (251, 120, 321, 159),
        (78, 134, 161, 183), (162, 151, 247, 203), (253, 156, 335, 206), (342, 147, 419, 192),
        (50, 192, 159, 265), (154, 202, 255, 277), (254, 202, 350, 267), (388, 200, 485, 268)]),
]

# Not part of the annotations or model scores.
HOLD = {
    "139700188": "printed bag hides much of the bread",
    "179039348": "printed bag and cropped edge",
    "127966804": "product variant and large opaque price sticker",
    "47793143": "stacked units on pegs, count uncertain",
    "106692047": "truncated muffins at both frame edges",
    "201778504": "truncated muffins at top and right",
    "10301636": "unbaked rolls",
    "48818117": "non-photographic",
}
