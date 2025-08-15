package main

import (
	"bufio"
	"encoding/csv"
	"fmt"
	"log"
	"os"
	"regexp"
	"strings"
	"time"
)

// LogEntry represents a parsed log entry for ML traininggit reset HEAD~1
type LogEntry struct {
	IPAddress      string
	Timestamp      string
	HTTPMethod     string
	RequestPath    string
	StatusCode     string
	BodyBytesSent  string
	Referrer       string
	UserAgent      string
	Namespace      string
	PodName        string
	LogLevel       string
	Component      string
}

// LogParser handles different log formats for ML training
type LogParser struct {
	patterns map[string]*regexp.Regexp
}

func NewLogParser() *LogParser {
	return &LogParser{
		patterns: map[string]*regexp.Regexp{
			// Pod header pattern: --- Logs dari pod: [pod-name] di namespace: [namespace] ---
			"pod_header": regexp.MustCompile(`^--- Logs dari pod: (\S+) di namespace: (\S+) ---$`),
			
			// Nginx access log format - more specific to capture all fields
			"nginx_access": regexp.MustCompile(`^(\d+\.\d+\.\d+\.\d+) - - \[([^\]]+)\] "(\w+) ([^"]*)" (\d+) (\d+|-) "([^"]*)" "([^"]*)" "([^"]*)"`),
			
			// Nginx error log format
			"nginx_error": regexp.MustCompile(`^(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}) \[(\w+)\] (\d+)#(\d+): (.+)`),
			
			// Docker entrypoint logs
			"docker_entrypoint": regexp.MustCompile(`^(/docker-entrypoint\.sh): (.+)`),
			
			// General application log with timestamp
			"app_log_with_timestamp": regexp.MustCompile(`^(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}) \[(\w+)\] (.+)`),
		},
	}
}

func (lp *LogParser) ParseLine(line string, defaultNamespace, defaultPod string) (*LogEntry, error) {
	line = strings.TrimSpace(line)
	if line == "" {
		return nil, fmt.Errorf("empty line")
	}

	// Check for pod header to extract pod name and namespace
	if matches := lp.patterns["pod_header"].FindStringSubmatch(line); matches != nil {
		return &LogEntry{
			PodName:   matches[1],
			Namespace: matches[2],
			Component: "pod_header",
			LogLevel:  "INFO",
		}, nil
	}

	// Try nginx access log format - this is the main format for ML training
	if matches := lp.patterns["nginx_access"].FindStringSubmatch(line); matches != nil {
		return &LogEntry{
			IPAddress:     matches[1],
			Timestamp:     matches[2],
			HTTPMethod:    matches[3],
			RequestPath:   matches[4],
			StatusCode:    matches[5],
			BodyBytesSent: matches[6],
			Referrer:      matches[7],
			UserAgent:     matches[8],
			Namespace:     defaultNamespace,
			PodName:       defaultPod,
			Component:     "nginx_access",
			LogLevel:      "INFO",
		}, nil
	}

	// Try nginx error log format
	if matches := lp.patterns["nginx_error"].FindStringSubmatch(line); matches != nil {
		return &LogEntry{
			Timestamp:  matches[1],
			LogLevel:   strings.ToUpper(matches[2]),
			Namespace:  defaultNamespace,
			PodName:    defaultPod,
			Component:  "nginx_error",
			RequestPath: fmt.Sprintf("Error: %s", matches[5]),
		}, nil
	}

	// Try docker entrypoint logs
	if matches := lp.patterns["docker_entrypoint"].FindStringSubmatch(line); matches != nil {
		return &LogEntry{
			Timestamp: time.Now().Format("2006-01-02 15:04:05"),
			LogLevel:  "INFO",
			Namespace: defaultNamespace,
			PodName:   defaultPod,
			Component: "docker_entrypoint",
			RequestPath: matches[2],
		}, nil
	}

	// Try application log with timestamp
	if matches := lp.patterns["app_log_with_timestamp"].FindStringSubmatch(line); matches != nil {
		return &LogEntry{
			Timestamp: matches[1],
			LogLevel:  strings.ToUpper(matches[2]),
			Namespace: defaultNamespace,
			PodName:   defaultPod,
			Component: "application",
			RequestPath: matches[3],
		}, nil
	}

	// Default case for other logs - skip these for ML training
	return nil, fmt.Errorf("log format not suitable for ML training")
}

func extractLogLevel(message string) string {
	levelPatterns := []string{"ERROR", "WARN", "WARNING", "INFO", "DEBUG", "TRACE", "FATAL", "PANIC"}
	
	upperMessage := strings.ToUpper(message)
	for _, level := range levelPatterns {
		if strings.Contains(upperMessage, "["+level+"]") || 
		   strings.Contains(upperMessage, level+":") ||
		   strings.HasPrefix(upperMessage, level+" ") {
			return level
		}
	}
	
	return "INFO" // default level
}

func parseLogFile(inputFile, outputFile, namespace, podName string) error {
	// Open input file
	file, err := os.Open(inputFile)
	if err != nil {
		return fmt.Errorf("error opening file: %v", err)
	}
	defer file.Close()

	// Create output CSV file
	csvFile, err := os.Create(outputFile)
	if err != nil {
		return fmt.Errorf("error creating CSV file: %v", err)
	}
	defer csvFile.Close()

	// Create CSV writer
	csvWriter := csv.NewWriter(csvFile)
	defer csvWriter.Flush()

	// Write CSV header for ML training
	header := []string{
		"ip_address", "timestamp", "http_method", "request_path", 
		"status_code", "body_bytes_sent", "referrer", "user_agent",
		"namespace", "pod_name", "log_level", "component",
	}
	if err := csvWriter.Write(header); err != nil {
		return fmt.Errorf("error writing header: %v", err)
	}

	// Initialize parser
	parser := NewLogParser()
	scanner := bufio.NewScanner(file)
	lineCount := 0
	successCount := 0
	skippedCount := 0
	
	// Track current pod context
	currentNamespace := namespace
	currentPod := podName

	// Process each line
	for scanner.Scan() {
		lineCount++
		line := scanner.Text()

		entry, err := parser.ParseLine(line, currentNamespace, currentPod)
		if err != nil {
			// Count skipped lines (empty lines, non-ML relevant logs)
			if !strings.Contains(err.Error(), "empty line") {
				skippedCount++
			}
			continue
		}

		// Update current pod context if this is a pod header
		if entry.Component == "pod_header" {
			currentNamespace = entry.Namespace
			currentPod = entry.PodName
			// Skip writing pod headers to CSV
			continue
		}

		// Only write access logs that are suitable for ML training
		if entry.Component == "nginx_access" {
			// Convert to CSV row
			row := []string{
				entry.IPAddress,
				entry.Timestamp,
				entry.HTTPMethod,
				entry.RequestPath,
				entry.StatusCode,
				entry.BodyBytesSent,
				entry.Referrer,
				entry.UserAgent,
				entry.Namespace,
				entry.PodName,
				entry.LogLevel,
				entry.Component,
			}

			if err := csvWriter.Write(row); err != nil {
				return fmt.Errorf("error writing row: %v", err)
			}

			successCount++
		}
	}

	if err := scanner.Err(); err != nil {
		return fmt.Errorf("error reading file: %v", err)
	}

	fmt.Printf("Total lines processed: %d\n", lineCount)
	fmt.Printf("Successfully parsed for ML training: %d\n", successCount)
	fmt.Printf("Skipped (non-access logs): %d\n", skippedCount)
	fmt.Printf("Output written to: %s\n", outputFile)

	return nil
}

func main() {
	if len(os.Args) < 2 {
		fmt.Println("Usage: go run main.go <input_log_file> [output_csv_file] [namespace] [pod_name]")
		fmt.Println()
		fmt.Println("This tool parses Kubernetes pod logs into structured CSV format for ML training.")
		fmt.Println("It focuses on nginx access logs with fields: ip_address, timestamp, http_method,")
		fmt.Println("request_path, status_code, body_bytes_sent, referrer, user_agent, etc.")
		fmt.Println()
		fmt.Println("Examples:")
		fmt.Println("  go run main.go all_apps_logs.txt")
		fmt.Println("  go run main.go all_apps_logs.txt ml_training_data.csv")
		fmt.Println("  go run main.go pod-logs.txt output.csv default my-pod")
		fmt.Println()
		fmt.Println("For collecting Kubernetes logs, you can use:")
		fmt.Println("  kubectl logs --all-namespaces --all-containers=true > all-pods.log")
		os.Exit(1)
	}

	inputFile := os.Args[1]
	outputFile := "ml_training_data.csv"
	namespace := "default"
	podName := "unknown"

	if len(os.Args) >= 3 {
		outputFile = os.Args[2]
	}
	if len(os.Args) >= 4 {
		namespace = os.Args[3]
	}
	if len(os.Args) >= 5 {
		podName = os.Args[4]
	}

	// Check if input file exists
	if _, err := os.Stat(inputFile); os.IsNotExist(err) {
		log.Fatalf("Input file does not exist: %s", inputFile)
	}

	fmt.Printf("Parsing log file for ML training: %s\n", inputFile)
	fmt.Printf("Default namespace: %s\n", namespace)
	fmt.Printf("Default pod name: %s\n", podName)
	fmt.Printf("Output CSV file: %s\n", outputFile)
	fmt.Println()

	if err := parseLogFile(inputFile, outputFile, namespace, podName); err != nil {
		log.Fatalf("Error: %v", err)
	}

	fmt.Println("Log parsing for ML training completed successfully!")
}
