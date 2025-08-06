package person

import (
	//"aod/person"
	//"fmt"
	"image"
	//"image/color"
	"log"
	//"math"
	//"os"
	//"path/filepath"
	//"time"

	"gocv.io/x/gocv"
	//"gonum.org/v1/gonum/floats"
)

type ObjectFeatures struct {
	MeanIntensity float64
	Area          float64
	AspectRatio   float64
	Bbox          image.Rectangle
	Center        image.Point
}

type RemovePerson struct{}

func (rp *RemovePerson) getBboxIntersectionPoints(bbox1, bbox2 image.Rectangle) *image.Rectangle {
	if bbox1.Max.X <= bbox2.Min.X || bbox2.Max.X <= bbox1.Min.X || bbox1.Max.Y <= bbox2.Min.Y || bbox2.Max.Y <= bbox1.Min.Y {
		return nil
	}

	return &image.Rectangle{
		Min: image.Point{
			X: max(bbox1.Min.X, bbox2.Min.X) - 1,
			Y: max(bbox1.Min.Y, bbox2.Min.Y) - 1,
		},
		Max: image.Point{
			X: min(bbox1.Max.X, bbox2.Max.X) + 1,
			Y: min(bbox1.Max.Y, bbox2.Max.Y) + 1,
		},
	}
}

func (rp *RemovePerson) getAllIntersections(bboxes1, bboxes2 []image.Rectangle) []image.Rectangle {

	var intersections []image.Rectangle
	for _, bbox1 := range bboxes1 {
		for _, bbox2 := range bboxes2 {

			if intersection := rp.getBboxIntersectionPoints(bbox1, bbox2); intersection != nil {
				intersections = append(intersections, *intersection)
			}
		}
	}
	return intersections
}

func (rp *RemovePerson) overlayBboxes(frame1 gocv.Mat, bboxes1 []image.Rectangle, frame2 gocv.Mat, bboxes2 []image.Rectangle) (gocv.Mat, []image.Rectangle) {

	if frame1.Size()[0] != frame2.Size()[0] || frame1.Size()[1] != frame2.Size()[1] {
		log.Fatal("Frames must have the same dimensions")
	}

	overlayFrame := frame1.Clone()
	intersections := rp.getAllIntersections(bboxes1, bboxes2)

	for _, bbox := range bboxes1 {

		roi := frame2.Region(bbox)
		roiMat := roi.Clone()
		for _, intersection := range intersections {

			if intersection.Max.X > roiMat.Cols() || intersection.Max.Y > roiMat.Rows() {
				continue // This resolves the 'frame 80' error 
			}

			if intersection.Min.X >= bbox.Min.X && intersection.Max.X <= bbox.Max.X && intersection.Min.Y >= bbox.Min.Y && intersection.Max.Y <= bbox.Max.Y {
				intersectRoi := roiMat.Region(intersection)
				intersectRoiMat := intersectRoi.Clone()
				overlayRegion := overlayFrame.Region(intersection)
				intersectRoiMat.CopyTo(&overlayRegion)
				intersectRoiMat.Close()
			}

		}

		overlayRegion := overlayFrame.Region(bbox)
		roiMat.CopyTo(&overlayRegion)
		roiMat.Close()
	}

	return overlayFrame, intersections
}

type ObjectTracker struct {
	ObjectHistories map[int][]ObjectFeatures
	StableObjects   map[int]int
}

func NewObjectTracker() *ObjectTracker {
	return &ObjectTracker{
		ObjectHistories: make(map[int][]ObjectFeatures),
		StableObjects:   make(map[int]int),
	}
}

func (ot *ObjectTracker) cleanupHistories(maxHistory, minFrames int, stabilityThreshold float64) {
	idsToRemove := make([]int, 0)
	for objID, history := range ot.ObjectHistories {
		if len(history) >= minFrames && float64(ot.StableObjects[objID])/float64(len(history)) < stabilityThreshold {
			idsToRemove = append(idsToRemove, objID)
		}
	}

	for objID, history := range ot.ObjectHistories {
		if len(history) > maxHistory {
			ot.ObjectHistories[objID] = history[len(history)-maxHistory:]
		}
	}

	for _, objID := range idsToRemove {
		delete(ot.ObjectHistories, objID)
		delete(ot.StableObjects, objID)
	}
}
