module github.com/owulveryck/onnx-go

go 1.25.9

require (
	github.com/chewxy/hm v1.0.0
	github.com/davecgh/go-spew v1.1.1
	github.com/disintegration/imaging v1.6.2
	github.com/gogo/protobuf v1.3.2
	github.com/golang/protobuf v1.5.4
	github.com/kelseyhightower/envconfig v1.4.0
	github.com/kr/pretty v0.3.0
	github.com/nfnt/resize v0.0.0-20180221191011-83c6a9932646
	github.com/pkg/errors v0.9.1
	github.com/sanity-io/litter v1.5.5
	github.com/stretchr/testify v1.12.1
	github.com/vincent-petithory/dataurl v1.0.0
	golang.org/x/image v0.39.0
	golang.org/x/sys v0.42.0
	golang.org/x/tools v0.43.0
	gonum.org/v1/gonum v0.18.0
	gorgonia.org/gorgonia v0.9.19-0.20261230035354-44c082452f7d //ct
	gorgonia.org/tensor v0.9.25-0.20261229031704-8fda3f20d5b0
)

require golang.org/x/tools/godoc v0.1.0-deprecated

require (
	github.com/apache/arrow/go/arrow v0.0.0-20211112161151-bc219186db40 // indirect
	github.com/awalterschulze/gographviz v2.0.3+incompatible // indirect
	github.com/chewxy/math32 v1.12.0 // indirect
	github.com/google/flatbuffers v26.12.11+incompatible // indirect
	github.com/google/uuid v1.3.0 // indirect
	github.com/kr/text v0.2.0 // indirect
	github.com/leesper/go_rng v0.0.0-20190531154944-a612b043e353 // indirect
	github.com/rogpeppe/go-internal v1.9.0 // indirect
	github.com/xtgo/set v1.0.0 // indirect
	github.com/yuin/goldmark v1.7.13 // indirect
	go.yaml.in/yaml/v3 v3.0.6 // indirect
	go4.org/unsafe/assume-no-moving-gc v0.0.0-20231121144256-b99613f794b6 // indirect
	golang.org/x/net v0.52.0 // indirect
	golang.org/x/xerrors v0.0.0-20240903120638-7835f813f4da // indirect
	google.golang.org/protobuf v1.36.12 // indirect
	gorgonia.org/cu v0.9.4 // indirect
	gorgonia.org/dawson v1.2.0 // indirect
	gorgonia.org/vecf32 v0.9.1-0.20261228221526-90d41cb39c88 // indirect
	gorgonia.org/vecf64 v0.9.1-0.20261228220846-cd898527cadd // indirect
)

replace gorgonia.org/gorgonia => github.com/fancybits/gorgonia v0.0.0-20261230045723-dd4c2f4a431c
