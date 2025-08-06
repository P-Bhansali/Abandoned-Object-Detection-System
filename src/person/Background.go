package person

import (
	"fmt"
	"image"
	"image/color"
	"log"
	//"math"
	"os"
	"path/filepath"
	"time"

	"gocv.io/x/gocv"
	//"gonum.org/v1/gonum/floats"
)

type BackgroundModel struct {
	Frame     gocv.Mat
	OutputDir string
	Model     *gocv.Net
	Blur      gocv.Mat
	Gray      gocv.Mat
	Bboxes    []image.Rectangle
}

func NewBackgroundModel(frame gocv.Mat, outputDir string) *BackgroundModel {
	if frame.Empty() {
		log.Fatal("Must provide valid frame")
	}

	bg := &BackgroundModel{
		Frame:     frame.Clone(),
		OutputDir: outputDir,
	}

	if outputDir != "" {
		if err := os.MkdirAll(outputDir, os.ModePerm); err != nil {
			log.Fatal(err)
		}
	}

	bg.Frame, bg.Bboxes = bg.frameMask()
	bg.updateModel(bg.Frame)
	return bg
}

func (bg *BackgroundModel) frameMask() (gocv.Mat, []image.Rectangle) {
	// Step 1: Frame Check
	if bg.Frame.Empty() {
		log.Fatal("No frame available for processing")
	}

	// Step 2: Initialize PersonProcessor
	personProcessor := NewPersonProcessor() //removed person from here

	// Step 3: Detect Persons in the Frame
	croppedBoxes, _, _ := personProcessor.DetectPerson(bg.Frame, 0.3)

	// Step 4: Create Mask and Bounding Boxes
	mask := gocv.NewMatWithSize(bg.Frame.Rows(), bg.Frame.Cols(), gocv.MatTypeCV8U)
	defer mask.Close()
	mask.SetTo(gocv.NewScalar(0, 0, 0, 0))

	bboxes := make([]image.Rectangle, 0)
	for _, bbox := range croppedBoxes {
		bboxes = append(bboxes, bbox)
		gocv.Rectangle(&mask, bbox, color.RGBA{255, 255, 255, 255}, -1)
	}

	// Step 5: Inpainting
	maskFrame := bg.Frame.Clone()
	// if len(bboxes) > 0 {
	// 	gocv.Inpaint(bg.Frame, mask, &maskFrame, 3, 1)
	// }

	// Step 6: Save Output
	if bg.OutputDir != "" {
		bg.saveBackgroundFrame(maskFrame)
	}

	return maskFrame, bboxes
}

func (bg *BackgroundModel) saveBackgroundFrame(frame gocv.Mat) {
	if bg.OutputDir != "" {
		timestamp := time.Now().Format("20060102-150405")
		filename := filepath.Join(bg.OutputDir, fmt.Sprintf("background_frame_%s.png", timestamp))
		if !gocv.IMWrite(filename, frame) {
			log.Fatal("Failed to save background frame")
		}
	}
}

func (bg *BackgroundModel) updateModel(frame gocv.Mat) {
	if frame.Empty() {
		log.Fatal("Cannot update model with empty frame")
	}

	bg.Frame = frame.Clone()
	bg.Gray = gocv.NewMat()
	gocv.CvtColor(bg.Frame, &bg.Gray, gocv.ColorBGRToGray)
	bg.Blur = gocv.NewMat()
	gocv.GaussianBlur(bg.Gray, &bg.Blur, image.Pt(5, 5), 0, 0, gocv.BorderDefault)
}

func (bg *BackgroundModel) resetBackground(currentFrame gocv.Mat) (gocv.Mat, []image.Rectangle) {
	bg.Frame = currentFrame.Clone()
	newBackground, newBboxes := bg.frameMask()
	bg.updateModel(newBackground)
	//bg.saveBackgroundFrame(newBackground)
	return newBackground, newBboxes
}
