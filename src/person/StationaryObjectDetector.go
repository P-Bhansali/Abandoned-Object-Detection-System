package person

import (
	"fmt"
	"image"
	"image/color"
	"log"
	"math"
	"os"
	"path/filepath"
	"time"

	"gocv.io/x/gocv"
	"gonum.org/v1/gonum/floats"
)

type StationaryObjectDetector struct {
	Height          int
	Width           int
	Area            int
	BlockSize       int
	Config          map[string]float64
	Frame           gocv.Mat
	FrameCounter    int
	RefreshCounter  int
	IsReset         bool
	LastResetFrame  int
	StationaryCount int
	UpdateFrame     gocv.Mat
	Background      *BackgroundModel
	Intersections   []image.Rectangle
	Tracker         *ObjectTracker
	OutputDir       string
	VideoWriters    map[string]*gocv.VideoWriter
	SSIMBaseline    float64
}

func NewStationaryObjectDetector(frame gocv.Mat, outputDir string) *StationaryObjectDetector {
	height := frame.Rows()
	width := frame.Cols()
	area := height * width
	blockSize := (height + width) / 2
	if blockSize%2 == 0 {
		blockSize++
	}

	config := map[string]float64{
		"MIN_AREA":                  float64(area) * 0.0003,
		"MAX_AREA":                  float64(area) * 0.6,
		"MATCH_THRESHOLD":           0.85,
		"CONSECUTIVE_FRAMES":        5,
		"POSITION_THRESHOLD":        5.0,
		"STABLE_THRESHOLD":          0.7,
		"MAX_HISTORY_LENGTH":        1000,
		"CLEANUP_THRESHOLD":         100,
		"MAX_STATIONARY_OBJECTS":    5,
		"BACKGROUND_RESET_COOLDOWN": 0,
	}

	sod := &StationaryObjectDetector{
		Height:          height,
		Width:           width,
		Area:            area,
		BlockSize:       blockSize,
		Config:          config,
		Frame:           frame.Clone(),
		FrameCounter:    0,
		RefreshCounter:  0,
		IsReset:         true,
		LastResetFrame:  0,
		StationaryCount: 0,
		Background:      NewBackgroundModel(frame, outputDir),
		Intersections:   make([]image.Rectangle, 0),
		Tracker:         NewObjectTracker(),
		OutputDir:       outputDir,
		VideoWriters:    make(map[string]*gocv.VideoWriter),
	}

	sod.Intersections = sod.Background.Bboxes //new line added
	if outputDir != "" {
		if err := os.MkdirAll(outputDir, os.ModePerm); err != nil {
			log.Fatal(err)
		}
	}

	return sod
}

func (sod *StationaryObjectDetector) calculateSSIM(img1, img2 gocv.Mat) float64 {
	// Convert images to float32 and normalize
	norm1 := gocv.NewMat()
	norm2 := gocv.NewMat()
	defer norm1.Close()
	defer norm2.Close()

	img1.ConvertTo(&norm1, gocv.MatTypeCV32F)
	img2.ConvertTo(&norm2, gocv.MatTypeCV32F)

	gocv.Normalize(norm1, &norm1, 0, 1, gocv.NormMinMax)
	gocv.Normalize(norm2, &norm2, 0, 1, gocv.NormMinMax)

	// Calculate difference
	diff := gocv.NewMat()
	defer diff.Close()
	gocv.AbsDiff(norm1, norm2, &diff)

	// Create binary mask
	mask := gocv.NewMat()
	defer mask.Close()
	gocv.Threshold(diff, &mask, 0.1, 1.0, gocv.ThresholdBinary)

	// Calculate SSIM
	nonZero := gocv.CountNonZero(mask)
	totalPixels := mask.Rows() * mask.Cols()
	return 1.0 - (float64(nonZero) / float64(totalPixels))
}

func (sod *StationaryObjectDetector) handleSSIMReset(frame, frameBlur gocv.Mat) {
	ssimValue := sod.calculateSSIM(sod.Background.Blur, frameBlur)

	if sod.SSIMBaseline == 0 {
		sod.SSIMBaseline = ssimValue
	} else {
		sod.SSIMBaseline = 0.5*ssimValue + 0.5*sod.SSIMBaseline
	}

	if ssimValue < sod.SSIMBaseline*0.95 {
		fmt.Printf("Updating background model at frame %d\n", sod.FrameCounter)
		sod.Background.Frame, sod.Intersections = sod.Background.resetBackground(frame)
		sod.RefreshCounter = 0
		//sod.SSIMBaseline = ssimValue
	}
}

func (sod *StationaryObjectDetector) ProcessFrame(frame gocv.Mat) gocv.Mat {
	if frame.Empty() {
		log.Fatal("Cannot process empty frame")
	}

	sod.FrameCounter++
	debugFrame := frame.Clone()

	// Initialize PersonProcessor and detect persons
	personProcessor := NewPersonProcessor()
	bboxes, labels, scores := personProcessor.DetectPerson(frame, 0.4) // Fix: Remove unused labels variable

	///
	person_boxes, heavyobject_boxes, associated_person_idx := HeavyAndPersonBoundingboxes(bboxes, labels)

	for i, box := range person_boxes {
		rect := image.Rect(box.Min.X, box.Min.Y, box.Dx(), box.Dy())
		if Contains(associated_person_idx, i) {
			fmt.Printf("??")
			gocv.Rectangle(&debugFrame, rect, color.RGBA{0, 0, 255, 0}, 1)
			gocv.PutText(&debugFrame, "person with heavy object", image.Pt(box.Min.X, box.Min.Y-10), gocv.FontHersheyDuplex, 0.5, color.RGBA{0, 0, 255, 0}, 1)
		} else {
			fmt.Printf("here")
			gocv.Rectangle(&debugFrame, rect, color.RGBA{0, 255, 0, 0}, 1)
			gocv.PutText(&debugFrame, "person", image.Pt(box.Min.X, box.Min.Y-10), gocv.FontHersheyDuplex, 0.5, color.RGBA{0, 255, 0, 0}, 1)
		}
	}

	for _, box := range heavyobject_boxes {
		rect := image.Rect(box.Min.X, box.Min.Y, box.Dx(), box.Dy())
		gocv.Rectangle(&debugFrame, rect, color.RGBA{255, 0, 0, 0}, 1)
		gocv.PutText(&debugFrame, "heavy object", image.Pt(box.Min.X, box.Min.Y-10), gocv.FontHersheyDuplex, 0.5, color.RGBA{255, 0, 0, 0}, 1)
	}

	// Add initial log to verify this section is reached
	log.Printf("Starting image saving process...")

	// Create output directory if it doesn't exist
	outputDir := "live_video_output"
	if err := os.MkdirAll(outputDir, os.ModePerm); err != nil {
		log.Printf("Error creating directory: %v", err)
	}

	// Get absolute path for better debugging
	absPath, err := filepath.Abs(outputDir)
	if err != nil {
		log.Printf("Error getting absolute path: %v", err)
	} else {
		log.Printf("Saving image to directory: %s", absPath)
	}

	// Check if debugFrame is valid
	if debugFrame.Empty() {
		log.Printf("Error: debugFrame is empty, cannot save image")
	} else {
		log.Printf("Debug frame dimensions: %dx%d", debugFrame.Cols(), debugFrame.Rows())
	}

	filename := filepath.Join(outputDir, "output1.jpg")
	log.Printf("Attempting to save image to: %s", filename)
	success := gocv.IMWrite(filename, debugFrame)
	if !success {
		log.Printf("Failed to save image: %s", filename)
	} else {
		log.Printf("Successfully saved image to: %s", filename)
	}

	// Also try saving to a different location as a fallback
	fallbackPath := "./output1.jpg"
	fallbackSuccess := gocv.IMWrite(fallbackPath, debugFrame)
	if fallbackSuccess {
		absPath, _ := filepath.Abs(fallbackPath)
		log.Printf("Successfully saved fallback image to: %s", absPath)
	}

	///

	debugDetections := make([]image.Rectangle, 0)
	for i, bbox := range bboxes {
		if scores[i] >= 0.4 {
			debugDetections = append(debugDetections, bbox)
		}
	}

	maskUpdate := &RemovePerson{}
	sod.RefreshCounter++

	if len(sod.Intersections) > 0 {
		sod.IsReset = false
		if sod.RefreshCounter == 1 {

			sod.UpdateFrame, sod.Intersections = maskUpdate.overlayBboxes(
				sod.Background.Frame, sod.Background.Bboxes,
				debugFrame, debugDetections,
			)
		} else {

			sod.UpdateFrame, sod.Intersections = maskUpdate.overlayBboxes(
				sod.UpdateFrame, sod.Intersections,
				debugFrame, debugDetections,
			)

		}
	}

	if len(sod.Intersections) == 0 && !sod.IsReset {
		sod.IsReset = true
		sod.Background.Frame, sod.Intersections = sod.Background.resetBackground(sod.UpdateFrame)
		sod.RefreshCounter = 0
	}

	frameGray := gocv.NewMat()
	defer frameGray.Close()
	gocv.CvtColor(frame, &frameGray, gocv.ColorBGRToGray)

	frameBlur := gocv.NewMat()
	defer frameBlur.Close()
	gocv.GaussianBlur(frameGray, &frameBlur, image.Pt(5, 5), 0, 0, gocv.BorderDefault)

	sod.handleSSIMReset(frame, frameBlur)

	frameDiff := gocv.NewMat()
	defer frameDiff.Close()
	gocv.AbsDiff(sod.Background.Blur, frameBlur, &frameDiff)

	thresh := gocv.NewMat()
	defer thresh.Close()
	gocv.AdaptiveThreshold(frameDiff, &thresh, 255,
		gocv.AdaptiveThresholdMean, gocv.ThresholdBinary,
		sod.BlockSize, -50)

	kernel := gocv.GetStructuringElement(gocv.MorphRect, image.Pt(9, 9))
	defer kernel.Close()
	kernel1 := gocv.GetStructuringElement(gocv.MorphRect, image.Pt(3, 3))
	defer kernel1.Close()

	gocv.MorphologyEx(thresh, &thresh, gocv.MorphClose, kernel)
	gocv.Erode(thresh, &thresh, kernel1)

	contours := gocv.FindContours(thresh, gocv.RetrievalExternal, gocv.ChainApproxSimple)
	currentObjects := make([]ObjectFeatures, 0)
	sod.StationaryCount = 0

	for i := 0; i < contours.Size(); i++ { // Fix: Properly iterate over PointsVector
		c := contours.At(i)
		area := gocv.ContourArea(c)
		if area >= sod.Config["MIN_AREA"] && area <= sod.Config["MAX_AREA"] {
			if features := sod.extractFeatures(frame, c); features != nil {
				bbox := features.Bbox
				fBox := image.Rect(bbox.Min.X, bbox.Min.Y, bbox.Size().X, bbox.Size().Y)
				shouldAdd := true

				for _, box := range debugDetections {

					if intersection := sod.intersectionArea(fBox, box); intersection != nil {
						shouldAdd = false
						break
					}
				}

				if shouldAdd {
					currentObjects = append(currentObjects, *features)

					//The below line displays green bounding boxes on any relative motion
					//gocv.Rectangle(&debugFrame, bbox, color.RGBA{0, 255, 0, 255}, 1)
				}
			}
		}
	}

	// Draw detected persons
	// for _, bbox := range debugDetections {
	// 	gocv.Rectangle(&debugFrame, bbox, color.RGBA{0, 0, 255, 255}, 1)
	// 	pt := image.Pt(bbox.Min.X, bbox.Min.Y-10)
	// 	gocv.PutText(&debugFrame, "Person", pt, gocv.FontHersheyDuplex, 0.5, color.RGBA{0, 0, 255, 255}, 1) // Fix: Use FontHersheyDuplex instead of undefined FontHersheySimplexFace
	// }

	matchedCurrent := make(map[int]bool)
	matchedExisting := make(map[int]bool)

	for i, currObj := range currentObjects {
		bestMatch := -1
		bestScore := 0.0

		for objID, history := range sod.Tracker.ObjectHistories {
			if !matchedExisting[objID] && len(history) > 0 {
				score := sod.matchObjects(currObj, history[len(history)-1])
				if score > bestScore && score > sod.Config["MATCH_THRESHOLD"] {
					bestScore = score
					bestMatch = objID
				}
			}
		}

		if bestMatch != -1 {
			matchedCurrent[i] = true
			matchedExisting[bestMatch] = true
			sod.Tracker.ObjectHistories[bestMatch] = append(sod.Tracker.ObjectHistories[bestMatch], currObj)
			history := sod.Tracker.ObjectHistories[bestMatch]

			if len(history) >= int(sod.Config["CONSECUTIVE_FRAMES"]) {
				recentHistory := history[len(history)-int(sod.Config["CONSECUTIVE_FRAMES"]):]
				if sod.isPositionStable(recentHistory) {
					sod.Tracker.StableObjects[bestMatch]++
					totalFrames := len(history)
					stabilityRatio := float64(sod.Tracker.StableObjects[bestMatch]) / float64(totalFrames)

					if stabilityRatio >= sod.Config["STABLE_THRESHOLD"] {
						sod.StationaryCount++
						bbox := currObj.Bbox
						gocv.Rectangle(&debugFrame, bbox, color.RGBA{255, 0, 0, 255}, 1)
						pt := image.Pt(bbox.Min.X, bbox.Min.Y-10)
						text := fmt.Sprintf("Stationary %d (%.2f)", bestMatch, stabilityRatio)
						gocv.PutText(&debugFrame, text, pt, gocv.FontHersheySimplex, 0.5, color.RGBA{255, 0, 0, 255}, 1)
					}
				}
			}
		}
	}

	if sod.FrameCounter%int(sod.Config["CLEANUP_THRESHOLD"]) == 0 {
		sod.Tracker.cleanupHistories(
			int(sod.Config["MAX_HISTORY_LENGTH"]),
			int(sod.Config["CONSECUTIVE_FRAMES"]),
			sod.Config["STABLE_THRESHOLD"],
		)
	}

	maxID := -1
	for id := range sod.Tracker.ObjectHistories {
		if id > maxID {
			maxID = id
		}
	}

	for i, obj := range currentObjects {
		if !matchedCurrent[i] {
			newID := maxID + 1
			sod.Tracker.ObjectHistories[newID] = []ObjectFeatures{obj}
		}
	}

	if sod.shouldUpdateBackground() {
		fmt.Printf("Updating background model at frame %d\n", sod.FrameCounter)
		fmt.Println("Bounding Boxes are more than threshold")
		sod.RefreshCounter = 0
		newBackground, newBboxes := sod.Background.resetBackground(frame)
		sod.Background.Frame = newBackground
		sod.Intersections = newBboxes
		sod.Tracker = NewObjectTracker()
		sod.LastResetFrame = sod.FrameCounter
	}

	if sod.OutputDir != "" {
		sod.WriteFrameToVideo("original", frame)
		sod.WriteFrameToVideo("detection", debugFrame)
	}

	//These lines act as simple headers indicating how many stationary objects have been detected
	// text := fmt.Sprintf("Stationary: %d | Total: %d", sod.StationaryCount, len(currentObjects))
	// gocv.PutText(&debugFrame, text, image.Pt(10, 30), gocv.FontHersheyDuplex, 1, color.RGBA{0, 255, 0, 255}, 2)

	return debugFrame
}

func (sod *StationaryObjectDetector) extractFeatures(frame gocv.Mat, contour gocv.PointVector) *ObjectFeatures {
	rect := gocv.BoundingRect(contour)
	if rect.Min.X < 0 || rect.Min.Y < 0 || rect.Dx() <= 0 || rect.Dy() <= 0 {
		return nil
	}
	if rect.Max.Y > frame.Rows() || rect.Max.X > frame.Cols() {
		return nil
	}

	roi := frame.Region(rect)
	if roi.Empty() {
		return nil
	}

	roiGray := gocv.NewMat()
	defer roiGray.Close()
	gocv.CvtColor(roi, &roiGray, gocv.ColorBGRToGray)

	// Manual mean calculation
	sum := 0.0
	count := 0

	// Get raw pixel data
	for row := 0; row < roiGray.Rows(); row++ {
		for col := 0; col < roiGray.Cols(); col++ {
			pixel := roiGray.GetUCharAt(row, col)
			sum += float64(pixel)
			count++
		}
	}

	// Calculate mean intensity
	meanIntensity := sum / float64(count)

	area := gocv.ContourArea(contour)
	aspectRatio := float64(rect.Dx()) / float64(rect.Dy())
	center := image.Pt(rect.Min.X+rect.Dx()/2, rect.Min.Y+rect.Dy()/2)

	return &ObjectFeatures{
		MeanIntensity: meanIntensity,
		Area:          area,
		AspectRatio:   aspectRatio,
		Bbox:          rect,
		Center:        center,
	}
}

func (sod *StationaryObjectDetector) matchObjects(obj1, obj2 ObjectFeatures) float64 {
	areaDiff := math.Min(obj1.Area, obj2.Area) / math.Max(obj1.Area, obj2.Area)
	intensityDiff := 1.0 - math.Abs(obj1.MeanIntensity-obj2.MeanIntensity)/255.0
	ratioDiff := 1.0 - math.Min(1.0, math.Abs(obj1.AspectRatio-obj2.AspectRatio))

	dx := math.Abs(float64(obj1.Center.X - obj2.Center.X))
	dy := math.Abs(float64(obj1.Center.Y - obj2.Center.Y))
	positionDiff := 1.0 - math.Min(1.0, math.Sqrt(dx*dx+dy*dy)/sod.Config["POSITION_THRESHOLD"])

	return (areaDiff + intensityDiff + ratioDiff + 3.0*positionDiff) / 6.0
}

func (sod *StationaryObjectDetector) isPositionStable(history []ObjectFeatures) bool {
	if len(history) < 2 {
		return false
	}

	movements := make([]float64, 0, len(history)-1)
	for i := 1; i < len(history); i++ {
		prevCenter := history[i-1].Center
		currCenter := history[i].Center
		dx := float64(currCenter.X - prevCenter.X)
		dy := float64(currCenter.Y - prevCenter.Y)
		movement := math.Sqrt(dx*dx + dy*dy)
		movements = append(movements, movement)
	}

	if len(movements) == 0 {
		return false
	}

	stableFrames := 0
	for _, m := range movements {
		if m <= sod.Config["POSITION_THRESHOLD"] {
			stableFrames++
		}
	}
	stabilityRatio := float64(stableFrames) / float64(len(movements))

	areas := make([]float64, len(history))
	for i, obj := range history {
		areas[i] = obj.Area
	}
	maxArea := floats.Max(areas)
	minArea := floats.Min(areas)
	areaVariation := (maxArea - minArea) / maxArea

	return stabilityRatio >= 0.8 && areaVariation < 0.2
}

func (sod *StationaryObjectDetector) shouldUpdateBackground() bool {
	return sod.FrameCounter-sod.LastResetFrame >= int(sod.Config["BACKGROUND_RESET_COOLDOWN"]) &&
		sod.StationaryCount > int(sod.Config["MAX_STATIONARY_OBJECTS"])
}

func (sod *StationaryObjectDetector) intersectionArea(overlapBox, objectBox image.Rectangle) *image.Rectangle {
	intersection := overlapBox.Intersect(objectBox)
	if intersection.Empty() {
		return nil
	}

	overlapArea := intersection.Dx() * intersection.Dy()
	objectArea := objectBox.Dx() * objectBox.Dy()
	if float64(overlapArea) < float64(objectArea)*0.5 {
		return &intersection
	}

	return nil
}

func (sod *StationaryObjectDetector) WriteFrameToVideo(name string, frame gocv.Mat) {
	if writer, ok := sod.VideoWriters[name]; ok && writer != nil {
		writer.Write(frame)
	}
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// Add these methods to the StationaryObjectDetector struct

func (sod *StationaryObjectDetector) InitializeVideoWriters(frameWidth, frameHeight, fps int) {
	timestamp := time.Now().Format("20060102-150405")

	// Initialize writer for original video
	originalPath := filepath.Join(sod.OutputDir, fmt.Sprintf("original_%s.avi", timestamp))
	originalWriter, err := gocv.VideoWriterFile(originalPath, "MJPG", float64(fps), frameWidth, frameHeight, true)
	if err != nil {
		log.Fatal("Failed to create original video writer:", err)
	}
	sod.VideoWriters["original"] = originalWriter

	// Initialize writer for detection video
	detectionPath := filepath.Join(sod.OutputDir, fmt.Sprintf("detection_%s.avi", timestamp))
	detectionWriter, err := gocv.VideoWriterFile(detectionPath, "MJPG", float64(fps), frameWidth, frameHeight, true)
	if err != nil {
		log.Fatal("Failed to create detection video writer:", err)
	}
	sod.VideoWriters["detection"] = detectionWriter
}

func (sod *StationaryObjectDetector) ReleaseVideoWriters() {
	for name, writer := range sod.VideoWriters {
		if writer != nil {
			writer.Close()
			delete(sod.VideoWriters, name)
		}
	}
}
