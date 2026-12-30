# BAKEVISION YOLO26n real tray candidates v2

Train candidates only. Three photos, ten croissant instances (class 1), all three with contact/occlusion. Two candidates from v1 are preserved byte-for-byte; one previously held photo was promoted. All photos originate from Flickr and are CC BY 2.0. Source annotations by Google Open Images are CC BY 4.0. Attribution, review results and class IDs are recorded in the CSV and JSON files.

Viewing derivatives in overlays were resized and annotated. The newly retrieved Flickr photos for screening include mixed unmapped pastries and a single croissant, so neither is in the train folder. Keep unsupported or ambiguous items out of the training set; omitting their labels in a partly labelled frame would train the detector to treat them as background. The independent evaluation split was preserved. Hashes cannot resolve all different views from the same physical capture session. No training performed.
