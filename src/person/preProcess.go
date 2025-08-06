package person

import (
	"image"
	"image/color"
	"math"

	"gocv.io/x/gocv"
)

func _det_long_max_rescale(img gocv.Mat, height int, width int, output_shape []int) (gocv.Mat, float64) {
	imgg := img.Clone()
	scale_factor := math.Min(float64(output_shape[1]-4)/float64(height), float64(output_shape[0]-4)/float64(width))
	if scale_factor != 1.0 {
		new_height, new_width := math.Round(float64(height)*scale_factor), math.Round(float64(width)*scale_factor)
		gocv.Resize(img, &imgg, image.Pt(int(new_width), int(new_height)), 0, 0, gocv.InterpolationDefault)
		return imgg, scale_factor
	} else {
		return imgg, scale_factor
	}
}

func _center_pad(img gocv.Mat, pad_value int, output_shape []int) (gocv.Mat, map[string][]int) {
	pad_height, pad_width := output_shape[0]-img.Rows(), output_shape[1]-img.Cols()
	pad_top, pad_left := pad_height/2, pad_width/2
	paddedImg := gocv.NewMat()
	blue := color.RGBA{R: 114, G: 114, B: 114}
	gocv.CopyMakeBorder(img, &paddedImg, pad_top, pad_height-pad_top, pad_left, pad_width-pad_left, gocv.BorderConstant, blue)
	padding := map[string][]int{"padding": {pad_top, pad_height - pad_top, pad_left, pad_width - pad_left}}
	return paddedImg, padding
}