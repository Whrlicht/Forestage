# JPS15 latency decomposition (ms)

Definition: short C<=4000, long C>4000; client backpressure=Request_arrival-arrival_time; server queue=waiting_to_running-Request_arrival; execution=inference_time.

|run|class|metric|mean|p50|p90|p99|
|---|---|---|---:|---:|---:|---:|
| gpu0|short|client backpressure|2331.62|2107.20|3991.23|4674.42|
| gpu0|short|server queue|3856.05|212.60|11012.44|16115.90|
| gpu0|short|execution|6700.90|4015.47|15888.28|34990.47|
| gpu0|long|client backpressure|2391.91|2357.17|4039.14|4936.92|
| gpu0|long|server queue|560834.47|624966.66|687911.66|699199.65|
| gpu0|long|execution|30504.80|26266.38|49794.21|77145.41|
| gpu1|short|client backpressure|3499.99|3447.36|5698.26|7775.70|
| gpu1|short|server queue|3671.46|158.88|10348.84|15959.64|
| gpu1|short|execution|6804.92|5545.66|12933.97|26458.33|
| gpu1|long|client backpressure|3498.93|3443.33|5769.81|6924.23|
| gpu1|long|server queue|483060.08|535033.04|588090.19|596516.45|
| gpu1|long|execution|26185.85|22665.64|41414.49|73801.32|
| gpu2|short|client backpressure|5005.70|4924.23|8059.85|8844.79|
| gpu2|short|server queue|3960.00|183.59|8391.82|22960.64|
| gpu2|short|execution|7556.05|7047.84|13711.20|22677.02|
| gpu2|long|client backpressure|5081.79|5150.22|7954.49|13109.84|
| gpu2|long|server queue|447137.35|499443.54|536363.30|546490.07|
| gpu2|long|execution|22501.65|20008.72|34441.19|60518.23|
| gpu3|short|client backpressure|7402.88|7745.63|10440.88|14111.99|
| gpu3|short|server queue|4810.54|212.68|11451.40|23623.26|
| gpu3|short|execution|8980.62|9202.07|11091.51|20084.96|
| gpu3|long|client backpressure|7464.69|7769.87|10456.31|15301.10|
| gpu3|long|server queue|432345.27|483289.42|520314.69|528031.52|
| gpu3|long|execution|18753.29|17718.28|27453.72|42472.30|
| gpu4|short|client backpressure|9431.48|10302.00|13563.61|14938.11|
| gpu4|short|server queue|4140.26|234.40|13792.72|26143.94|
| gpu4|short|execution|10686.33|12126.23|13837.13|17266.17|
| gpu4|long|client backpressure|9440.21|10364.42|13678.80|14935.83|
| gpu4|long|server queue|431618.33|490055.08|522956.94|539295.24|
| gpu4|long|execution|14931.85|14132.06|24021.30|34059.26|
| gpu5|short|client backpressure|12117.43|14044.70|15675.74|21090.74|
| gpu5|short|server queue|6207.65|304.16|18104.98|34410.73|
| gpu5|short|execution|13289.44|14672.41|17508.35|21153.34|
| gpu5|long|client backpressure|12439.88|14114.60|15846.68|21078.91|
| gpu5|long|server queue|426820.70|496391.02|526302.19|541453.62|
| gpu5|long|execution|13974.76|13248.32|18913.47|29608.85|
|dynamic gpu5|short|client backpressure|5805.76|5250.83|11109.69|12637.69|
|dynamic gpu5|short|server queue|1625.49|136.61|386.28|12717.00|
|dynamic gpu5|short|execution|7313.81|6735.62|11980.31|14634.92|
|dynamic gpu5|long|client backpressure|5895.61|5272.04|11149.02|12594.32|
|dynamic gpu5|long|server queue|506028.13|562006.93|618174.42|627606.37|
|dynamic gpu5|long|execution|27649.73|26217.72|45803.48|60746.98|
