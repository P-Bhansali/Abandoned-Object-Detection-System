package person

import (
	"fmt"
	"image"
	"math"

	ort "github.com/yalue/onnxruntime_go"
	"gocv.io/x/gocv"
)


type PersonProcessor struct {
	vehicleInputSize             []int
	thresholdVehicleDetection    float32
	thresholdIOUVehicleDetection float32
	viewLabels                   []string
}

var (
	UseCoreML                 = false
	Blank                     []float32
	VehicleDetectionModelPath = "./models/yolov9m_new.onnx"
	VehicleDetectionSession   ModelSession
)

type ModelSession struct {
	Session *ort.AdvancedSession
	Input   *ort.Tensor[float32]
	Output1 *ort.Tensor[float32]
}

var instance *PersonProcessor

func NewPersonProcessor() *PersonProcessor {
	if instance == nil {
		instance = &PersonProcessor{
			vehicleInputSize:             []int{640, 640},
			viewLabels:                   []string{"person", "bus"},
			thresholdVehicleDetection:    0.4,
			thresholdIOUVehicleDetection: 0.45,
		}
	}
	return instance
}

func (v *PersonProcessor) DetectPerson(img gocv.Mat, detThreshold float32) ([]image.Rectangle, []string, []float32) {
	height, width := img.Rows(), img.Cols()
	imgg, scale_factor := _det_long_max_rescale(img, height, width, v.vehicleInputSize)
	imgg, padding := _center_pad(imgg, 114, v.vehicleInputSize)
	imggImage, _ := imgg.ToImage()
	red := []float32{}
	green := []float32{}
	blue := []float32{}
	for y := 0; y < 640; y++ {
		for x := 0; x < 640; x++ {
			r, g, b, _ := imggImage.At(x, y).RGBA()
			blue = append(blue, float32(b/257)/255.0)
			green = append(green, float32(g/257)/255.0)
			red = append(red, float32(r/257)/255.0)
		}
	}
	input := append(red, green...)
	input = append(input, blue...)
	var err error
	if VehicleDetectionSession.Session == nil {
		VehicleDetectionSession, err = InitVehicleDetectionSession(input)
		if err != nil {
			fmt.Println(err)
		}
	}
	output1, err := runInference(VehicleDetectionSession, input)
	if err != nil {
		panic(err)
	}
	bboxes := process_output(output1, int64(width), int64(height), padding, float32(scale_factor), detThreshold, v.thresholdIOUVehicleDetection)
	boundingBoxes := make([]image.Rectangle, 0)
	labels := make([]string, 0)
	scores := make([]float32, 0)
	imgWidth := img.Cols()
	imgHeight := img.Rows()
	for _, bbox := range bboxes {
		x1 := int(math.Max(0, math.Min(float64(imgWidth), bbox[0].(float64))))
		y1 := int(math.Max(0, math.Min(float64(imgHeight), bbox[1].(float64))))
		x2 := int(math.Max(0, math.Min(float64(imgWidth), bbox[2].(float64))))
		y2 := int(math.Max(0, math.Min(float64(imgHeight), bbox[3].(float64))))
		if x2 <= x1 || y2 <= y1 {
			continue
		}
		rect := image.Rect(x1, y1, x2, y2)
		boundingBoxes = append(boundingBoxes, rect)
		labels = append(labels, bbox[4].(string))
		scores = append(scores, bbox[5].(float32))
	}
	imgg.Close()
	imggImage = nil
	return boundingBoxes, labels, scores
}

