package person

import (
	"fmt"
	"image"

	//"io"
	"math"
	"runtime"
	"sort"

	//"github.com/nfnt/resize"
	ort "github.com/yalue/onnxruntime_go"
	"gocv.io/x/gocv"
)


type Index struct {
	index   int
	classID int
}

var indices = []Index {
	{4 * 8400, 0},
	{6 * 8400, 2},
	{7 * 8400, 2},
	{9 * 8400, 2},
	{11 * 8400, 2},
	{28 * 8400, 24},
	{30 * 8400, 26},
	{32 * 8400, 28},
	{60 * 8400, 56},
	{61 * 8400, 57},
	{64 * 8400, 60},
	{66 * 8400, 62},
	{67 * 8400, 63},
	{72 * 8400, 68},
	{73 * 8400, 69},
	{76 * 8400, 72},
}


//24, 26, 28, 56, 57, 60, 62, 63, 68, 69, 72

// func process_output(output []float32, img_width, img_height int64, padding map[string][]int, scale_factor float32, probThreshold float32, iouThreshold float32) [][]interface{} {
// 	pad_top, _, pad_left, _ := padding["padding"][0], padding["padding"][1], padding["padding"][2], padding["padding"][3]
// 	boxes := [][]interface{}{}
// 	for i := 0; i < 8400; i++ {
// 		maxProb := float32(0)
// 		classID := -1
// 		for _, item := range indices {
// 			score := output[i+item.index]
// 			if score > maxProb {
// 				maxProb = score
// 				classID = item.classID
// 			}
// 		}
// 		if maxProb < probThreshold {
// 			continue
// 		}
// 		x := output[i]
// 		y := output[i+8400]
// 		w := output[i+2*8400]
// 		h := output[i+3*8400]
// 		x1 := (x - w/2 - float32(pad_left)) / scale_factor
// 		y1 := (y - h/2 - float32(pad_top)) / scale_factor
// 		x2 := (x + w/2 - float32(pad_left)) / scale_factor
// 		y2 := (y + h/2 - float32(pad_top)) / scale_factor
// 		if x1 < float32(img_width) && y1 < float32(img_height) {
// 			boxes = append(boxes, []interface{}{
// 				float64(x1), float64(y1),
// 				float64(x2), float64(y2),
// 				yolo_classes[classID],
// 				maxProb,
// 			})
// 		}
// 	}
// 	sort.Slice(boxes, func(i, j int) bool {
// 		return boxes[i][5].(float32) > boxes[j][5].(float32)
// 	})
// 	result := [][]interface{}{}
// 	for len(boxes) > 0 {
// 		result = append(result, boxes[0])
// 		tmp := [][]interface{}{}
// 		for _, box := range boxes[1:] {
// 			if iou(boxes[0], box) < float64(iouThreshold) {
// 				tmp = append(tmp, box)
// 			}
// 		}
// 		boxes = tmp
// 	}

// 	return result
// }

func process_output(output []float32, img_width, img_height int64, padding map[string][]int, scale_factor float32, probThreshold float32, iouThreshold float32) [][]interface{} {
	pad_top, _, pad_left, _ := padding["padding"][0], padding["padding"][1], padding["padding"][2], padding["padding"][3]

	classBoxes := make(map[int][]image.Rectangle)
	classScores := make(map[int][]float32)

	for i := 0; i < 8400; i++ {
		maxProb := float32(0)
		classID := -1

		for _, item := range indices {
			score := output[i+item.index]
			if score > maxProb {
				maxProb = score
				classID = item.classID
			}
		}

		if maxProb < probThreshold {
			continue
		}

		x := output[i]
		y := output[i+8400]
		w := output[i+2*8400]
		h := output[i+3*8400]

		x1 := int((x - w/2 - float32(pad_left)) / scale_factor)
		y1 := int((y - h/2 - float32(pad_top)) / scale_factor)
		x2 := int((x + w/2 - float32(pad_left)) / scale_factor)
		y2 := int((y + h/2 - float32(pad_top)) / scale_factor)

		if x1 < int(img_width) && y1 < int(img_height) {
			box := image.Rectangle{
				Min: image.Point{X: x1, Y: y1},
				Max: image.Point{X: x2, Y: y2},
			}

			if _, exists := classBoxes[classID]; !exists {
				classBoxes[classID] = make([]image.Rectangle, 0)
				classScores[classID] = make([]float32, 0)
			}
			classBoxes[classID] = append(classBoxes[classID], box)
			classScores[classID] = append(classScores[classID], maxProb)
		}
	}

	result := make([][]interface{}, 0)
	for classID, boxes := range classBoxes {
		scores := classScores[classID]

		idxs := gocv.NMSBoxes(boxes, scores, probThreshold, iouThreshold)

		for _, idx := range idxs {
			box := boxes[idx]
			result = append(result, []interface{}{
				float64(box.Min.X),
				float64(box.Min.Y),
				float64(box.Max.X),
				float64(box.Max.Y),
				yolo_classes[classID],
				scores[idx],
			})
		}
	}

	sort.Slice(result, func(i, j int) bool {
		return result[i][5].(float32) > result[j][5].(float32)
	})

	return result
}

func iou(box1, box2 []interface{}) float64 {
	return intersection(box1, box2) / union(box1, box2)
}

func union(box1, box2 []interface{}) float64 {
	box1_x1, box1_y1, box1_x2, box1_y2 := box1[0].(float64), box1[1].(float64), box1[2].(float64), box1[3].(float64)
	box2_x1, box2_y1, box2_x2, box2_y2 := box2[0].(float64), box2[1].(float64), box2[2].(float64), box2[3].(float64)
	box1_area := (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
	box2_area := (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
	return box1_area + box2_area - intersection(box1, box2)
}

func intersection(box1, box2 []interface{}) float64 {
	box1_x1, box1_y1, box1_x2, box1_y2 := box1[0].(float64), box1[1].(float64), box1[2].(float64), box1[3].(float64)
	box2_x1, box2_y1, box2_x2, box2_y2 := box2[0].(float64), box2[1].(float64), box2[2].(float64), box2[3].(float64)
	x1 := math.Max(box1_x1, box2_x1)
	y1 := math.Max(box1_y1, box2_y1)
	x2 := math.Min(box1_x2, box2_x2)
	y2 := math.Min(box1_y2, box2_y2)
	return (x2 - x1) * (y2 - y1)
}

func InitVehicleDetectionSession(input []float32) (ModelSession, error) {
	fmt.Println("Gets Called Multiple TImes")
	ort.SetSharedLibraryPath(getSharedLibPath())
	err := ort.InitializeEnvironment()
	if err != nil {
		fmt.Println(err)
	}

	inputShape := ort.NewShape(1, 3, 640, 640)
	inputTensor, err := ort.NewTensor(inputShape, input)
	if err != nil {
		return ModelSession{}, err
	}
	outputShape := ort.NewShape(1, 84, 8400)
	outputTensor, err := ort.NewEmptyTensor[float32](outputShape)
	if err != nil {
		return ModelSession{}, err
	}
	options, e := ort.NewSessionOptions()
	if e != nil {
		return ModelSession{}, err
	}

	if UseCoreML {
		e = options.AppendExecutionProviderCoreML(0)
		if e != nil {
			options.Destroy()
			return ModelSession{}, err
		}
		defer options.Destroy()
	}

	session, err := ort.NewAdvancedSession(VehicleDetectionModelPath,
		[]string{"images"}, []string{"output0"},
		[]ort.ArbitraryTensor{inputTensor}, []ort.ArbitraryTensor{outputTensor}, options)

	if err != nil {
		return ModelSession{}, err
	}

	modelSes := ModelSession{
		Session: session,
		Input:   inputTensor,
		// Output:  outputTensor,
		Output1: outputTensor,
	}

	return modelSes, err
}

func getSharedLibPath() string {
	if runtime.GOOS == "windows" {
		if runtime.GOARCH == "amd64" {
			return "./third_party/onnxruntime.dll"
		}
	}
	if runtime.GOOS == "darwin" {
		if runtime.GOARCH == "arm64" {
			return "./third_party/onnxruntime_arm64.dylib"
		}
	}
	if runtime.GOOS == "linux" {
		if runtime.GOARCH == "arm64" {
			return "./third_party/onnxruntime_arm64.so"
		}
		return "./third_party/onnxruntime.so"
	}
	panic("Unable to find a version of the onnxruntime library supporting this system.")
}

var yolo_classes = []string{
	"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
	"traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
	"sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie",
	"suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
	"skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
	"bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
	"cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
	"remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
	"clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
}

func runInference(modelSes ModelSession, input []float32) ([]float32, error) {
	inTensor := modelSes.Input.GetData()
	copy(inTensor, input)
	err := modelSes.Session.Run()
	if err != nil {
		return nil, err
	}
	return modelSes.Output1.GetData(), nil
}
