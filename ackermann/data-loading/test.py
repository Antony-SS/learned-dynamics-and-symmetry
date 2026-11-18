from load import load_forzaeth_prepared

def test():
    try:
        topics = load_forzaeth_prepared()
        print(f"Successfully loaded dataset bag.")
        print("Found the following ROS topics for your equivariance study:")
        for topic, msgtype in sorted(topics.items()):
            print(f" - {topic} ({msgtype})")
        
    except Exception as e:
        print(f"Test failed: {e}")

if __name__ == "__main__":
    test()