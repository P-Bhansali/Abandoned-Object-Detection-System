package person

import (
	"image"
	//"log"
	//"gocv.io/x/gocv"
)

var (
	PERSON_CLASS         = 0
	HEAVY_OBJECT_CLASSES = []int{24, 26, 28, 56, 57, 60, 62, 63, 68, 69, 72}
	AREA_RATIO           = 0.28
)

// func get_intersections(box1, box2 image.Rectangle) int {
// 	// Find the intersection rectangle
// 	intersection := box1.Intersect(box2)

// 	// If there's no intersection, the area will be 0
// 	return intersection.Dx() * intersection.Dy()
// }

func get_area_ratio(box1, box2 image.Rectangle) float64 {
	area1 := box1.Dx() * box1.Dy()
	area2 := box2.Dx() * box2.Dy()

	if area1 <= 0 || area2 <= 0 {
		return 0
	}
	return float64(area1) / float64(area2)
}

func associate_person_with_heavy_object(person_boxes, object_boxes []image.Rectangle, area_ratio float64) []int {
	associated_persons_idx := []int{}
	for i, person := range person_boxes {
		for _, object := range object_boxes {
			if !person.Intersect(object).Empty() && get_area_ratio(object, person) >= area_ratio {
				associated_persons_idx = append(associated_persons_idx, i)
			}
		}
	}
	return associated_persons_idx
}

// func abs(a int) int {
// 	if a < 0 {
// 		return -a
// 	}
// 	return a
// }

func Contains(slice []int, val int) bool {
	for _, v := range slice {
		if v == val {
			return true
		}
	}
	return false
}

func HeavyAndPersonBoundingboxes(boundingBoxes []image.Rectangle, labels []string) ([]image.Rectangle, []image.Rectangle, []int) {
	person_boxes := make([]image.Rectangle, 0)
	heavyobject_boxes := make([]image.Rectangle, 0)

	heavyObjectMap := make(map[string]bool)
	for _, classID := range []int{24, 26, 28, 56, 57, 60, 62, 63, 68, 69, 72} {
		heavyObjectMap[yolo_classes[classID]] = true
	}

	personLabel := yolo_classes[0]

	for i, box := range boundingBoxes {
		label := labels[i]

		if label == personLabel {
			person_boxes = append(person_boxes, box)
			continue
		}

		if heavyObjectMap[label] {
			heavyobject_boxes = append(heavyobject_boxes, box)
		}
	}

	associated_persons_idx := associate_person_with_heavy_object(person_boxes, heavyobject_boxes, AREA_RATIO)

	return person_boxes, heavyobject_boxes, associated_persons_idx
}
