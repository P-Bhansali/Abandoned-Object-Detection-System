package main

import (
	"aod/src/person"
	"fmt"

	//"image"
	//"image/color"
	"log"
	//"math"
	"os"
	//"path/filepath"
	//"time"

	"gocv.io/x/gocv"
	//"gonum.org/v1/gonum/floats"
)

// func main() {
// 	videoPath := "/Users/pranitbhansali/Downloads/woman-carrying-a-heavy-suitcase.jpg"
// 	cap, err := gocv.VideoCaptureFile(videoPath)
// 	if err != nil {
// 		log.Fatal("Could not open video source:", err)
// 	}
// 	defer cap.Close()

// 	frameWidth := int(cap.Get(gocv.VideoCaptureFrameWidth))
// 	frameHeight := int(cap.Get(gocv.VideoCaptureFrameHeight))
// 	fps := int(cap.Get(gocv.VideoCaptureFPS))

// 	initialFrame := gocv.NewMat()
// 	if ok := cap.Read(&initialFrame); !ok {
// 		log.Fatal("Could not read initial frame")
// 	}
// 	defer initialFrame.Close()

// 	outputDir := "live_video_output"
// 	if err := os.MkdirAll(outputDir, os.ModePerm); err != nil {
// 		log.Fatal("Failed to create output directory:", err)
// 	}

// 	detector := person.NewStationaryObjectDetector(initialFrame, outputDir)
// 	detector.InitializeVideoWriters(frameWidth, frameHeight, fps)
// 	defer detector.ReleaseVideoWriters()

// 	frameNumber := 0
// 	for {
// 		frame := gocv.NewMat()
// 		if ok := cap.Read(&frame); !ok {
// 			break
// 		}

// 		// Process every 3rd frame instead of every fps frames
// 		// This provides better temporal resolution while still maintaining performance
// 		if frameNumber%fps == 0 {
// 			fmt.Printf("Processing frame %d\n", frameNumber)
// 			debugFrame := detector.ProcessFrame(frame)
// 			//detector.WriteFrameToVideo("original", frame)
// 			detector.WriteFrameToVideo("detection", debugFrame)
// 			debugFrame.Close()
// 		}

// 		frame.Close()
// 		frameNumber++
// 	}
// }

func main() {
	imagePath := "/Users/pranitbhansali/Downloads/woman-carrying-a-heavy-suitcase.jpg"
	
	// Read the image directly instead of treating it as a video
	frame := gocv.IMRead(imagePath, gocv.IMReadColor)
	if frame.Empty() {
		log.Fatal("Could not read image file:", imagePath)
	}
	defer frame.Close()
	
	fmt.Println("Successfully loaded image, dimensions:", frame.Rows(), "x", frame.Cols())

	outputDir := "live_video_output"
	if err := os.MkdirAll(outputDir, os.ModePerm); err != nil {
		log.Fatal("Failed to create output directory:", err)
	}

	// Initialize detector with the image
	detector := person.NewStationaryObjectDetector(frame, outputDir)
	
	// Process the image
	fmt.Println("Processing image...")
	resultFrame := detector.ProcessFrame(frame)
	
	// Save the result
	outputPath := outputDir + "/result.jpg"
	fmt.Println("Saving result to:", outputPath)
	success := gocv.IMWrite(outputPath, resultFrame)
	
	if success {
		fmt.Println("Successfully saved result image")
	} else {
		fmt.Println("Failed to save result image")
	}
	
	resultFrame.Close()
}
